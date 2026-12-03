use actix_web::{
    body::MessageBody,
    dev::{ServiceRequest, ServiceResponse},
    http::{header, Method},
    middleware::{from_fn, Next},
    web, App, Error, HttpRequest, HttpResponse, HttpServer,
};
use dotenvy::dotenv;
use linfa::prelude::*;
use linfa_trees::{DecisionTree, SplitQuality};
use ndarray::{Array1, Array2};
use serde::{Deserialize, Serialize};
use std::{
    collections::VecDeque,
    env,
    fs::{self, File},
    io::{BufRead, BufReader},
    path::Path,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::{SystemTime, UNIX_EPOCH},
};
use tokio::{
    fs::OpenOptions,
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader as TokioBufReader},
    sync::{mpsc, RwLock},
    time::{interval, Duration, MissedTickBehavior},
};

type CorsDecisionTree = DecisionTree<f64, usize>;
type SharedModel = Arc<RwLock<CorsDecisionTree>>;

/// Конфигурация приложения, загружаемая из .env или переменных окружения
#[derive(Clone, Debug)]
struct AppConfig {
    server_addr: String,
    admin_secret_token: String,
    trusted_origins: Vec<String>,
    model_path: String,
    logs_path: String,
    max_log_entries: usize,
    rotation_threshold: usize,
    retrain_interval_secs: u64,
    min_new_logs_for_retrain: usize,
}

impl AppConfig {
    fn from_env() -> Self {
        let _ = dotenv();

        let admin_secret_token = env::var("ADMIN_SECRET_TOKEN")
            .expect("Критическая ошибка: переменная ADMIN_SECRET_TOKEN не задана");

        let trusted_origins: Vec<String> = env::var("TRUSTED_ORIGINS")
            .unwrap_or_else(|_| "https://example.com".to_string())
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();

        let max_log_entries: usize = env::var("MAX_LOG_ENTRIES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(10_000);

        let rotation_threshold: usize = env::var("ROTATION_THRESHOLD")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(max_log_entries + 2_000);

        let retrain_interval_secs: u64 = env::var("RETRAIN_INTERVAL_SECS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(3600);

        let min_new_logs_for_retrain: usize = env::var("MIN_NEW_LOGS_FOR_RETRAIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(100);

        Self {
            server_addr: env::var("SERVER_ADDR").unwrap_or_else(|_| "127.0.0.1:8080".to_string()),
            admin_secret_token,
            trusted_origins,
            model_path: env::var("MODEL_PATH")
                .unwrap_or_else(|_| "cors_tree_model.json".to_string()),
            logs_path: env::var("LOGS_PATH").unwrap_or_else(|_| "traffic_logs.jsonl".to_string()),
            max_log_entries,
            rotation_threshold,
            retrain_interval_secs,
            min_new_logs_for_retrain,
        }
    }
}

/// Запись лога для последующего дообучения модели
#[derive(Serialize, Deserialize, Debug, Clone)]
struct TrafficLogEntry {
    timestamp: u64,
    features: Vec<f64>,
    predicted_safe: bool,
    final_status: u16,
    label: usize,
}

/// Подсчет текущего количества строк в файле при старте
async fn count_lines(path: &str) -> usize {
    let Ok(file) = tokio::fs::File::open(path).await else {
        return 0;
    };
    let mut reader = TokioBufReader::new(file).lines();
    let mut count = 0;
    while let Ok(Some(_)) = reader.next_line().await {
        count += 1;
    }
    count
}

/// Атомарная ротация логов: оставляет последние `keep_last` записей
async fn rotate_log_file(path: &str, keep_last: usize) -> std::io::Result<usize> {
    let file = tokio::fs::File::open(path).await?;
    let mut reader = TokioBufReader::new(file).lines();

    let mut recent_lines = VecDeque::with_capacity(keep_last);
    while let Some(line) = reader.next_line().await? {
        if recent_lines.len() == keep_last {
            recent_lines.pop_front();
        }
        recent_lines.push_back(line);
    }

    let kept_count = recent_lines.len();
    let temp_path = format!("{}.tmp", path);

    let mut temp_file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&temp_path)
        .await?;

    for mut line in recent_lines {
        line.push('\n');
        temp_file.write_all(line.as_bytes()).await?;
    }
    temp_file.flush().await?;
    drop(temp_file);

    tokio::fs::rename(&temp_path, path).await?;

    Ok(kept_count)
}

/// Фоновый воркер для неблокирующей записи и ротации логов
async fn spawn_log_writer(
    mut rx: mpsc::Receiver<TrafficLogEntry>,
    config: Arc<AppConfig>,
    new_logs_counter: Arc<AtomicUsize>,
) {
    let mut current_lines = count_lines(&config.logs_path).await;

    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&config.logs_path)
        .await
        .expect("Не удалось открыть файл логов");

    while let Some(entry) = rx.recv().await {
        if let Ok(mut line) = serde_json::to_string(&entry) {
            line.push('\n');
            if let Err(e) = file.write_all(line.as_bytes()).await {
                eprintln!("[LogWriter] Ошибка записи в лог: {}", e);
                continue;
            }

            current_lines += 1;
            new_logs_counter.fetch_add(1, Ordering::Relaxed);

            if current_lines >= config.rotation_threshold {
                let _ = file.flush().await;
                drop(file);

                match rotate_log_file(&config.logs_path, config.max_log_entries).await {
                    Ok(new_count) => {
                        current_lines = new_count;
                        println!(
                            "[LogWriter] Ротация выполнена. Оставлено {} свежих записей.",
                            current_lines
                        );
                    }
                    Err(e) => eprintln!("[LogWriter] Ошибка ротации логов: {}", e),
                }

                file = OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&config.logs_path)
                    .await
                    .expect("Не удалось переоткрыть файл логов после ротации");
            }
        }
    }
}

/// Фоновый планировщик переобучения модели по таймеру
async fn spawn_auto_retrainer(
    shared_model: SharedModel,
    config: Arc<AppConfig>,
    new_logs_counter: Arc<AtomicUsize>,
) {
    let mut ticker = interval(Duration::from_secs(config.retrain_interval_secs));
    ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);

    ticker.tick().await;

    loop {
        ticker.tick().await;

        let new_records = new_logs_counter.load(Ordering::Relaxed);
        if new_records < config.min_new_logs_for_retrain {
            println!(
                "[Auto-Retrain] Пропуск: накоплено {} новых записей (минимум {}).",
                new_records, config.min_new_logs_for_retrain
            );
            continue;
        }

        println!(
            "[Auto-Retrain] Запуск планового переобучения ({} новых записей)...",
            new_records
        );

        let cfg_clone = config.clone();
        let train_result = tokio::task::spawn_blocking(move || {
            train_and_save_model(
                &cfg_clone.model_path,
                &cfg_clone.logs_path,
                cfg_clone.max_log_entries,
            )
        })
        .await;

        match train_result {
            Ok(new_model) => {
                let mut model_guard = shared_model.write().await;
                *model_guard = new_model;
                new_logs_counter.store(0, Ordering::Relaxed);
                println!("[Auto-Retrain] Модель успешно обновлена.");
            }
            Err(e) => {
                eprintln!("[Auto-Retrain] Ошибка в потоке обучения: {}", e);
            }
        }
    }
}

/// Извлечение числовых признаков из HTTP-запроса
fn extract_features(req: &ServiceRequest, config: &AppConfig) -> Vec<f64> {
    let headers = req.headers();

    let origin_score = match headers.get(header::ORIGIN).and_then(|h| h.to_str().ok()) {
        Some(origin) if config.trusted_origins.iter().any(|t| t == origin) => 1.0,
        Some(_) => 0.5,
        None => 0.0,
    };

    let method_score = match *req.method() {
        Method::OPTIONS => 1.0,
        Method::GET | Method::HEAD => 0.8,
        Method::POST | Method::PUT => 0.5,
        Method::DELETE => 0.2,
        _ => 0.0,
    };

    let ua_score = match headers.get(header::USER_AGENT).and_then(|h| h.to_str().ok()) {
        Some(ua)
            if ua.len() > 20
                && (ua.contains("Mozilla") || ua.contains("Chrome") || ua.contains("Safari")) =>
        {
            1.0
        }
        Some(ua) if !ua.is_empty() => 0.4,
        _ => 0.0,
    };

    let auth_score =
        if headers.contains_key(header::AUTHORIZATION) || headers.contains_key(header::COOKIE) {
            1.0
        } else {
            0.0
        };

    vec![origin_score, method_score, ua_score, auth_score]
}

/// Обучение дерева решений на базовых правилах и последних `max_entries` записях лога
fn train_and_save_model(
    model_path: &str,
    logs_path: &str,
    max_entries: usize,
) -> CorsDecisionTree {
    let mut flat_features: Vec<f64> = vec![
        1.0, 1.0, 1.0, 0.0,
        1.0, 0.8, 1.0, 1.0,
        1.0, 0.5, 1.0, 1.0,
        1.0, 0.2, 1.0, 1.0,
        0.5, 0.8, 1.0, 0.0,
        0.5, 0.5, 1.0, 0.0,
        0.5, 0.5, 1.0, 1.0,
        0.5, 0.2, 1.0, 1.0,
        1.0, 0.5, 0.4, 0.0,
        0.0, 0.5, 0.0, 0.0,
        0.0, 0.8, 0.0, 0.0,
    ];
    let mut targets_vec: Vec<usize> = vec![1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0];

    if Path::new(logs_path).exists() {
        if let Ok(file) = File::open(logs_path) {
            let reader = BufReader::new(file);
            let mut recent_entries = VecDeque::with_capacity(max_entries);

            for line in reader.lines().map_while(Result::ok) {
                if let Ok(entry) = serde_json::from_str::<TrafficLogEntry>(&line) {
                    if entry.features.len() == 4 {
                        if recent_entries.len() == max_entries {
                            recent_entries.pop_front();
                        }
                        recent_entries.push_back(entry);
                    }
                }
            }

            let added_count = recent_entries.len();
            for entry in recent_entries {
                flat_features.extend(entry.features);
                targets_vec.push(entry.label);
            }
            println!(
                "[Trainer] Загружено {} актуальных записей из логов.",
                added_count
            );
        }
    }

    let num_samples = targets_vec.len();
    let features = Array2::from_shape_vec((num_samples, 4), flat_features)
        .expect("Ошибка формирования матрицы признаков");
    let targets = Array1::from(targets_vec);

    let dataset = Dataset::new(features, targets);

    let model = DecisionTree::params()
        .split_quality(SplitQuality::Gini)
        .max_depth(Some(5))
        .min_weight_split(2.0)
        .fit(&dataset)
        .expect("Ошибка обучения дерева решений");

    let serialized = serde_json::to_string_pretty(&model).expect("Ошибка сериализации модели");
    fs::write(model_path, serialized).expect("Не удалось сохранить файл модели");

    model
}

fn load_or_train_model(
    model_path: &str,
    logs_path: &str,
    max_entries: usize,
) -> CorsDecisionTree {
    if Path::new(model_path).exists() {
        let data = fs::read_to_string(model_path).expect("Ошибка чтения файла модели");
        serde_json::from_str(&data).expect("Ошибка десериализации дерева решений")
    } else {
        println!("[Startup] Файл модели не найден. Выполняется первичное обучение...");
        train_and_save_model(model_path, logs_path, max_entries)
    }
}

/// Middleware для динамической проверки CORS через DecisionTree
async fn cors_tree_middleware(
    req: ServiceRequest,
    next: Next<impl MessageBody + 'static>,
) -> Result<ServiceResponse<impl MessageBody>, Error> {
    if req.path().starts_with("/admin/") {
        return Ok(next.call(req).await?.map_into_left_body());
    }

    let config = req
        .app_data::<web::Data<Arc<AppConfig>>>()
        .expect("AppConfig не найден")
        .clone();

    let model_lock = req
        .app_data::<web::Data<SharedModel>>()
        .expect("SharedModel не найдена")
        .clone();

    let log_sender = req
        .app_data::<web::Data<mpsc::Sender<TrafficLogEntry>>>()
        .expect("Канал логирования не найден")
        .clone();

    let features_vec = extract_features(&req, &config);
    let features_array =
        Array2::from_shape_vec((1, 4), features_vec.clone()).expect("Ошибка формы массива");

    let is_safe = {
        let model = model_lock.read().await;
        model.predict(&features_array)[0] == 1
    };

    let origin_header = req.headers().get(header::ORIGIN).cloned();
    let is_options = req.method() == Method::OPTIONS;

    let mut res = if !is_safe {
        req.into_response(HttpResponse::Forbidden().json(serde_json::json!({
            "error": "Blocked by DecisionTree CORS policy"
        })))
        .map_into_right_body()
    } else if is_options {
        req.into_response(HttpResponse::Ok().finish())
            .map_into_right_body()
    } else {
        next.call(req).await?.map_into_left_body()
    };

    let status_code = res.status().as_u16();

    if is_safe {
        let headers = res.headers_mut();
        if let Some(origin) = origin_header {
            headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, origin);
            headers.insert(
                header::ACCESS_CONTROL_ALLOW_CREDENTIALS,
                header::HeaderValue::from_static("true"),
            );
        }
        headers.insert(
            header::ACCESS_CONTROL_ALLOW_METHODS,
            header::HeaderValue::from_static("GET, POST, DELETE, OPTIONS"),
        );
        headers.insert(
            header::ACCESS_CONTROL_ALLOW_HEADERS,
            header::HeaderValue::from_static("Content-Type, Authorization"),
        );
    }

    let training_label = if is_safe && status_code < 400 { 1 } else { 0 };

    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();

    let log_entry = TrafficLogEntry {
        timestamp,
        features: features_vec,
        predicted_safe: is_safe,
        final_status: status_code,
        label: training_label,
    };

    let _ = log_sender.try_send(log_entry);

    Ok(res)
}

async fn api_resource() -> impl actix_web::Responder {
    HttpResponse::Ok().json(serde_json::json!({
        "status": "success",
        "message": "Запрос прошел ML-фильтрацию"
    }))
}

/// Защищенный эндпоинт ручного переобучения модели
async fn retrain_endpoint(
    req: HttpRequest,
    model_lock: web::Data<SharedModel>,
    config: web::Data<Arc<AppConfig>>,
    new_logs_counter: web::Data<Arc<AtomicUsize>>,
) -> impl actix_web::Responder {
    let is_localhost = req
        .peer_addr()
        .map(|addr| addr.ip().is_loopback())
        .unwrap_or(false);

    if !is_localhost {
        return HttpResponse::Forbidden().json(serde_json::json!({
            "error": "Доступ разрешен только с localhost"
        }));
    }

    let provided_token = req
        .headers()
        .get("X-Admin-Token")
        .and_then(|h| h.to_str().ok())
        .unwrap_or("");

    if provided_token != config.admin_secret_token {
        return HttpResponse::Unauthorized().json(serde_json::json!({
            "error": "Неверный или отсутствующий X-Admin-Token"
        }));
    }

    let cfg_clone = config.get_ref().clone();
    let new_model = web::block(move || {
        train_and_save_model(
            &cfg_clone.model_path,
            &cfg_clone.logs_path,
            cfg_clone.max_log_entries,
        )
    })
    .await
    .expect("Ошибка в потоке обучения");

    let mut model_guard = model_lock.write().await;
    *model_guard = new_model;
    new_logs_counter.store(0, Ordering::Relaxed);

    HttpResponse::Ok().json(serde_json::json!({
        "status": "Дерево решений успешно переобучено и обновлено в памяти"
    }))
}

#[actix_web::main]
async fn main() -> std::io::Result<()> {
    let config = Arc::new(AppConfig::from_env());

    let initial_model = load_or_train_model(
        &config.model_path,
        &config.logs_path,
        config.max_log_entries,
    );
    let shared_model: SharedModel = Arc::new(RwLock::new(initial_model));
    let new_logs_counter = Arc::new(AtomicUsize::new(0));

    let (log_tx, log_rx) = mpsc::channel::<TrafficLogEntry>(10_000);
    tokio::spawn(spawn_log_writer(
        log_rx,
        config.clone(),
        new_logs_counter.clone(),
    ));

    tokio::spawn(spawn_auto_retrainer(
        shared_model.clone(),
        config.clone(),
        new_logs_counter.clone(),
    ));

    let server_addr = config.server_addr.clone();
    println!("Сервер запущен на http://{}", server_addr);

    HttpServer::new(move || {
        App::new()
            .app_data(web::Data::new(config.clone()))
            .app_data(web::Data::new(shared_model.clone()))
            .app_data(web::Data::new(log_tx.clone()))
            .app_data(web::Data::new(new_logs_counter.clone()))
            .wrap(from_fn(cors_tree_middleware))
            .route("/api/resource", web::get().to(api_resource))
            .route("/api/resource", web::post().to(api_resource))
            .route("/admin/retrain", web::post().to(retrain_endpoint))
    })
    .bind(&server_addr)?
    .run()
    .await
}
