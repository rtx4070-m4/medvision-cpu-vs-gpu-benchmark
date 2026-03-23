<?php
/**
 * AI Medical Imaging — PHP Lightweight API
 * =========================================
 * Lightweight REST endpoints for status, quick prediction,
 * and benchmark result retrieval.
 *
 * Run:  php -S 0.0.0.0:8080 api.php
 *
 * Endpoints:
 *   GET  /health            — liveness probe
 *   GET  /api/status        — system status JSON
 *   GET  /api/results       — latest benchmark results
 *   POST /api/predict       — quick inference (calls Python API)
 *   GET  /api/graphs        — list of available graph files
 */

declare(strict_types=1);

// ── CORS & headers ──────────────────────────────────────────
header("Access-Control-Allow-Origin: *");
header("Access-Control-Allow-Methods: GET, POST, OPTIONS");
header("Access-Control-Allow-Headers: Content-Type, Authorization");
header("Content-Type: application/json; charset=utf-8");

if ($_SERVER['REQUEST_METHOD'] === 'OPTIONS') {
    http_response_code(204);
    exit;
}

// ── Config ──────────────────────────────────────────────────
const PYTHON_API_URL  = 'http://localhost:8000';
const RESULTS_DIR     = __DIR__ . '/../results';
const GRAPHS_DIR      = __DIR__ . '/../graphs';
const LOG_FILE        = __DIR__ . '/../logs/php_api.log';
const VERSION         = '1.0.0';

// ── Simple router ───────────────────────────────────────────
$path   = parse_url($_SERVER['REQUEST_URI'], PHP_URL_PATH);
$method = $_SERVER['REQUEST_METHOD'];

log_request($method, $path);

match (true) {
    $path === '/health'                        => handle_health(),
    $path === '/api/status'   && $method==='GET'  => handle_status(),
    $path === '/api/results'  && $method==='GET'  => handle_results(),
    $path === '/api/predict'  && $method==='POST' => handle_predict(),
    $path === '/api/graphs'   && $method==='GET'  => handle_graphs(),
    default                                        => handle_not_found($path),
};

// ── Handlers ────────────────────────────────────────────────

function handle_health(): void {
    respond(200, [
        'status'    => 'ok',
        'service'   => 'AI Medical Imaging PHP API',
        'version'   => VERSION,
        'timestamp' => date('c'),
    ]);
}

function handle_status(): void {
    $python_ok = check_python_api();
    $results   = scan_results_dir();
    $graphs    = scan_graphs_dir();

    respond(200, [
        'status'          => $python_ok ? 'operational' : 'degraded',
        'php_version'     => PHP_VERSION,
        'api_version'     => VERSION,
        'python_api'      => $python_ok ? 'up' : 'down',
        'results_files'   => count($results),
        'graphs_available'=> count($graphs),
        'server_time'     => date('c'),
        'memory_usage_mb' => round(memory_get_usage(true) / 1048576, 2),
    ]);
}

function handle_results(): void {
    $files = scan_results_dir();

    if (empty($files)) {
        respond(200, ['results' => [], 'message' => 'No benchmark results yet']);
        return;
    }

    // Return the most recent JSON result
    usort($files, fn($a, $b) => filemtime(RESULTS_DIR."/$b") <=> filemtime(RESULTS_DIR."/$a"));

    $latest = RESULTS_DIR . '/' . $files[0];
    $raw    = file_get_contents($latest);
    $data   = json_decode($raw, true);

    if ($data === null) {
        // CSV fallback
        $rows = parse_csv_results($latest);
        respond(200, ['source' => $files[0], 'rows' => $rows]);
        return;
    }

    respond(200, ['source' => $files[0], 'data' => $data]);
}

function handle_predict(): void {
    $body = file_get_contents('php://input');
    $json = json_decode($body, true);

    if (empty($json['image_base64'])) {
        respond(400, ['error' => 'Missing image_base64 field']);
        return;
    }

    // Forward to Python FastAPI
    $ch = curl_init(PYTHON_API_URL . '/predict/base64');
    curl_setopt_array($ch, [
        CURLOPT_RETURNTRANSFER => true,
        CURLOPT_POST           => true,
        CURLOPT_POSTFIELDS     => $body,
        CURLOPT_HTTPHEADER     => ['Content-Type: application/json'],
        CURLOPT_TIMEOUT        => 30,
    ]);

    $response  = curl_exec($ch);
    $http_code = curl_getinfo($ch, CURLINFO_HTTP_CODE);
    $error     = curl_error($ch);
    curl_close($ch);

    if ($error) {
        respond(502, ['error' => 'Python API unreachable', 'detail' => $error]);
        return;
    }

    $result = json_decode($response, true);
    respond($http_code, $result ?? ['error' => 'Invalid response from Python API']);
}

function handle_graphs(): void {
    $files = scan_graphs_dir();

    respond(200, [
        'count'  => count($files),
        'graphs' => array_map(fn($f) => [
            'filename'    => $f,
            'size_kb'     => round(filesize(GRAPHS_DIR."/$f") / 1024, 1),
            'modified_at' => date('c', filemtime(GRAPHS_DIR."/$f")),
            'url'         => "/graphs/$f",
        ], $files),
    ]);
}

function handle_not_found(string $path): void {
    respond(404, [
        'error'     => 'Not found',
        'path'      => $path,
        'available' => [
            'GET  /health',
            'GET  /api/status',
            'GET  /api/results',
            'POST /api/predict',
            'GET  /api/graphs',
        ],
    ]);
}

// ── Helpers ─────────────────────────────────────────────────

function respond(int $code, array $data): void {
    http_response_code($code);
    echo json_encode($data, JSON_PRETTY_PRINT | JSON_UNESCAPED_SLASHES);
    exit;
}

function check_python_api(): bool {
    $ch = curl_init(PYTHON_API_URL . '/health');
    curl_setopt_array($ch, [
        CURLOPT_RETURNTRANSFER => true,
        CURLOPT_TIMEOUT        => 3,
        CURLOPT_NOBODY         => false,
    ]);
    $result = curl_exec($ch);
    $code   = curl_getinfo($ch, CURLINFO_HTTP_CODE);
    curl_close($ch);
    return $code === 200;
}

function scan_results_dir(): array {
    if (!is_dir(RESULTS_DIR)) return [];
    return array_values(array_filter(
        scandir(RESULTS_DIR),
        fn($f) => preg_match('/\.(json|csv)$/', $f)
    ));
}

function scan_graphs_dir(): array {
    if (!is_dir(GRAPHS_DIR)) return [];
    return array_values(array_filter(
        scandir(GRAPHS_DIR),
        fn($f) => preg_match('/\.(png|jpg|svg)$/', $f)
    ));
}

function parse_csv_results(string $path): array {
    $rows = [];
    if (($fh = fopen($path, 'r')) === false) return $rows;
    $headers = fgetcsv($fh);
    if (!$headers) { fclose($fh); return $rows; }
    while (($row = fgetcsv($fh)) !== false) {
        $rows[] = array_combine($headers, $row);
    }
    fclose($fh);
    return $rows;
}

function log_request(string $method, string $path): void {
    $dir = dirname(LOG_FILE);
    if (!is_dir($dir)) @mkdir($dir, 0755, true);
    $line = sprintf("[%s] %s %s  ip=%s\n",
        date('Y-m-d H:i:s'),
        $method, $path,
        $_SERVER['REMOTE_ADDR'] ?? 'unknown'
    );
    @file_put_contents(LOG_FILE, $line, FILE_APPEND);
}
