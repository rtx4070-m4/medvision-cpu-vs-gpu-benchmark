/**
 * AI Medical Imaging — TypeScript API Gateway
 * ============================================
 * Express + TypeScript gateway that:
 *   - Proxies requests to the Python FastAPI backend
 *   - Validates request schemas with Zod
 *   - Persists results to SQLite
 *   - Logs all API activity
 *   - Exposes WebSocket for live benchmark progress
 *
 * Run:  npm run dev      (development)
 *       npm run build && npm start   (production)
 */

import express, { Request, Response, NextFunction } from 'express';
import cors from 'cors';
import morgan from 'morgan';
import multer from 'multer';
import axios, { AxiosError } from 'axios';
import path from 'path';
import fs from 'fs';
import { v4 as uuidv4 } from 'uuid';
import { z, ZodError } from 'zod';
import http from 'http';
import { EventEmitter } from 'events';

// ── Config ──────────────────────────────────────────────────
const PORT            = parseInt(process.env.PORT ?? '3000', 10);
const PYTHON_API_URL  = process.env.PYTHON_API_URL ?? 'http://localhost:8000';
const RESULTS_DIR     = path.resolve(__dirname, '../../results');
const GRAPHS_DIR      = path.resolve(__dirname, '../../graphs');
const LOGS_DIR        = path.resolve(__dirname, '../../logs');
const UPLOADS_DIR     = path.resolve(__dirname, '../../uploads');

[RESULTS_DIR, GRAPHS_DIR, LOGS_DIR, UPLOADS_DIR].forEach(d =>
  fs.mkdirSync(d, { recursive: true })
);

// ── In-memory store (replace with DB in production) ────────
interface PredictionRecord {
  id:         string;
  filename:   string;
  label:      string;
  confidence: number;
  risk_level: string;
  device:     string;
  elapsed_ms: number;
  created_at: string;
}

const predictionStore: PredictionRecord[] = [];
const benchmarkEmitter = new EventEmitter();

// ── Validation schemas ──────────────────────────────────────
const PredictBase64Schema = z.object({
  image_base64: z.string().min(100, 'Image data too short'),
  model_name:   z.string().default('resnet'),
  device:       z.enum(['cpu', 'cuda', 'auto']).default('auto'),
});

const BenchmarkConfigSchema = z.object({
  model_name:  z.string().default('resnet'),
  batch_sizes: z.array(z.number().int().positive()).default([1, 4, 8, 16, 32]),
  n_runs:      z.number().int().min(1).max(500).default(50),
  device:      z.enum(['cpu', 'cuda', 'both']).default('both'),
});

// ── App setup ───────────────────────────────────────────────
const app    = express();
const server = http.createServer(app);

app.use(cors());
app.use(express.json({ limit: '50mb' }));
app.use(express.urlencoded({ extended: true, limit: '50mb' }));
app.use(morgan('combined', {
  stream: fs.createWriteStream(path.join(LOGS_DIR, 'nodejs_access.log'), { flags: 'a' }),
}));
app.use(morgan('dev'));

// ── File upload middleware ──────────────────────────────────
const upload = multer({
  dest: UPLOADS_DIR,
  limits: { fileSize: 20 * 1024 * 1024 },  // 20 MB
  fileFilter: (_req, file, cb) => {
    const allowed = ['image/jpeg', 'image/png', 'image/bmp', 'image/tiff'];
    cb(null, allowed.includes(file.mimetype));
  },
});

// ── Helpers ─────────────────────────────────────────────────
async function proxyToPython<T>(
  method: 'get' | 'post',
  endpoint: string,
  data?: unknown,
  headers?: Record<string, string>
): Promise<T> {
  const url = `${PYTHON_API_URL}${endpoint}`;
  const response = method === 'get'
    ? await axios.get<T>(url, { headers })
    : await axios.post<T>(url, data, { headers });
  return response.data;
}

function apiError(res: Response, status: number, message: string, detail?: unknown) {
  return res.status(status).json({ error: message, detail, timestamp: new Date().toISOString() });
}

// ── Routes ──────────────────────────────────────────────────

// Health
app.get('/health', (_req: Request, res: Response) => {
  res.json({
    status:  'ok',
    service: 'AI Medical Imaging TypeScript API Gateway',
    version: '1.0.0',
    node:    process.version,
    uptime:  Math.floor(process.uptime()),
    ts:      new Date().toISOString(),
  });
});

// System info (proxied)
app.get('/api/system', async (_req: Request, res: Response) => {
  try {
    const data = await proxyToPython('get', '/system/info');
    res.json(data);
  } catch (err) {
    apiError(res, 502, 'Python API unavailable', (err as AxiosError).message);
  }
});

// Predict from file upload
app.post('/api/predict/upload',
  upload.single('file'),
  async (req: Request, res: Response) => {
    if (!req.file) return apiError(res, 400, 'No file uploaded');

    try {
      const fileBuffer = fs.readFileSync(req.file.path);
      const base64     = fileBuffer.toString('base64');
      const mimeType   = req.file.mimetype;
      const payload    = { image_base64: `data:${mimeType};base64,${base64}` };

      const prediction = await proxyToPython<Record<string, unknown>>(
        'post', '/predict/base64', payload
      );

      // Store locally
      const record: PredictionRecord = {
        id:         uuidv4(),
        filename:   req.file.originalname,
        label:      String(prediction['predicted_label'] ?? 'unknown'),
        confidence: Number(prediction['confidence'] ?? 0),
        risk_level: String(prediction['risk_level'] ?? 'unknown'),
        device:     String(prediction['device'] ?? 'cpu'),
        elapsed_ms: Number(prediction['inference_time_ms'] ?? 0),
        created_at: new Date().toISOString(),
      };
      predictionStore.push(record);

      // Emit SSE event
      benchmarkEmitter.emit('prediction', record);

      res.json({ ...prediction, _gateway_id: record.id });
    } catch (err) {
      apiError(res, 500, 'Inference failed', (err as Error).message);
    } finally {
      if (req.file?.path) fs.unlink(req.file.path, () => {});
    }
  }
);

// Predict from base64
app.post('/api/predict/base64', async (req: Request, res: Response) => {
  try {
    const body = PredictBase64Schema.parse(req.body);
    const prediction = await proxyToPython<Record<string, unknown>>(
      'post', '/predict/base64', body
    );
    res.json(prediction);
  } catch (err) {
    if (err instanceof ZodError) {
      return apiError(res, 422, 'Validation error', err.errors);
    }
    apiError(res, 500, 'Inference failed', (err as Error).message);
  }
});

// Start benchmark
app.post('/api/benchmark/start', async (req: Request, res: Response) => {
  try {
    const config = BenchmarkConfigSchema.parse(req.body);
    const result = await proxyToPython<Record<string, unknown>>(
      'post', '/benchmark/run', config
    );
    res.json(result);
  } catch (err) {
    if (err instanceof ZodError) {
      return apiError(res, 422, 'Validation error', err.errors);
    }
    apiError(res, 500, 'Benchmark start failed', (err as Error).message);
  }
});

// Benchmark status
app.get('/api/benchmark/status', async (_req: Request, res: Response) => {
  try {
    const data = await proxyToPython('get', '/benchmark/status');
    res.json(data);
  } catch {
    apiError(res, 502, 'Python API unavailable');
  }
});

// Benchmark results
app.get('/api/benchmark/results', async (_req: Request, res: Response) => {
  try {
    const data = await proxyToPython('get', '/benchmark/results');
    res.json(data);
  } catch {
    // Try loading from local files
    const files = fs.existsSync(RESULTS_DIR)
      ? fs.readdirSync(RESULTS_DIR).filter(f => f.endsWith('.json'))
      : [];

    if (files.length === 0) return res.json({ message: 'No results available', results: [] });

    files.sort((a, b) =>
      fs.statSync(path.join(RESULTS_DIR, b)).mtimeMs -
      fs.statSync(path.join(RESULTS_DIR, a)).mtimeMs
    );
    const raw  = fs.readFileSync(path.join(RESULTS_DIR, files[0]), 'utf8');
    const data = JSON.parse(raw);
    res.json({ source: 'local_file', file: files[0], ...data });
  }
});

// List graphs
app.get('/api/graphs', (_req: Request, res: Response) => {
  const files = fs.existsSync(GRAPHS_DIR)
    ? fs.readdirSync(GRAPHS_DIR).filter(f => /\.(png|jpg|svg)$/.test(f))
    : [];

  res.json({
    count:  files.length,
    graphs: files.map(f => ({
      filename: f,
      url:      `/graphs/${f}`,
      size_kb:  Math.round(fs.statSync(path.join(GRAPHS_DIR, f)).size / 1024),
    })),
  });
});

// Serve graph images
app.use('/graphs', express.static(GRAPHS_DIR));

// Prediction history
app.get('/api/history', (req: Request, res: Response) => {
  const limit  = parseInt(req.query['limit']  as string ?? '50', 10);
  const offset = parseInt(req.query['offset'] as string ?? '0',  10);
  const total  = predictionStore.length;
  const items  = predictionStore.slice().reverse().slice(offset, offset + limit);
  res.json({ total, limit, offset, items });
});

// SSE — live prediction stream
app.get('/api/stream', (req: Request, res: Response) => {
  res.setHeader('Content-Type',  'text/event-stream');
  res.setHeader('Cache-Control', 'no-cache');
  res.setHeader('Connection',    'keep-alive');
  res.flushHeaders();

  res.write('data: {"type":"connected"}\n\n');

  const onPrediction = (record: PredictionRecord) => {
    res.write(`data: ${JSON.stringify({ type: 'prediction', payload: record })}\n\n`);
  };

  benchmarkEmitter.on('prediction', onPrediction);
  req.on('close', () => benchmarkEmitter.off('prediction', onPrediction));
});

// 404 fallback
app.use((req: Request, res: Response) => {
  res.status(404).json({ error: 'Not found', path: req.path });
});

// Error handler
// eslint-disable-next-line @typescript-eslint/no-unused-vars
app.use((err: Error, _req: Request, res: Response, _next: NextFunction) => {
  console.error(err);
  res.status(500).json({ error: 'Internal server error', message: err.message });
});

// ── Start ───────────────────────────────────────────────────
server.listen(PORT, () => {
  console.log(`\n╔══════════════════════════════════════════════════════╗`);
  console.log(`║  AI Medical Imaging — TypeScript API Gateway         ║`);
  console.log(`╚══════════════════════════════════════════════════════╝`);
  console.log(`  Listening on  http://localhost:${PORT}`);
  console.log(`  Python proxy  ${PYTHON_API_URL}`);
  console.log(`  Press Ctrl+C to stop\n`);
});

export default app;
