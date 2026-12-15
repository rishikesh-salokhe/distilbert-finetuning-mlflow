'use client';
import { useState, useEffect, useCallback } from 'react';

type Run = {
  strategy: string;
  val_f1: number;
  train_loss: number;
  training_time_min: number;
  trainable_params: string;
};

const API = process.env.NEXT_PUBLIC_API_URL ?? 'http://localhost:8000';

const STRATEGIES = [
  { key: 'frozen', label: 'Frozen Backbone' },
  { key: 'lora', label: 'LoRA (r=16)' },
  { key: 'full', label: 'Full Fine-tune' },
];

// Saved results from the project's own MLflow runs (3 epochs, 2,000 train / 500 eval sentences, CPU).
// Shown only when the API has no runs or cannot be reached.
const DEMO: Run[] = [
  { strategy: 'Frozen Backbone', val_f1: 0.8317, train_loss: 0.3791, training_time_min: 4.3, trainable_params: '592,130' },
  { strategy: 'LoRA (r=16)', val_f1: 0.8677, train_loss: 0.2581, training_time_min: 8.0, trainable_params: '887,042' },
  { strategy: 'Full Fine-tune', val_f1: 0.8493, train_loss: 0.1287, training_time_min: 13.4, trainable_params: '66,955,010' },
];

function MiniBar({ value, max, color = 'bg-blue-500' }: { value: number; max: number; color?: string }) {
  return (
    <div className="flex items-center gap-2">
      <div className="flex-1 h-2 bg-gray-100 rounded-full overflow-hidden">
        <div
          className={`h-full ${color} rounded-full transition-all`}
          style={{ width: `${Math.min(100, (value / max) * 100)}%` }}
        />
      </div>
      <span className="text-xs text-gray-500 w-10 text-right">{value.toFixed(2)}</span>
    </div>
  );
}

export default function Dashboard() {
  const [runs, setRuns] = useState<Run[]>(DEMO);
  const [isDemo, setIsDemo] = useState(true);
  const [loading, setLoading] = useState(true);
  const [training, setTraining] = useState<string[]>([]);
  const [epochs, setEpochs] = useState(3);
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadRuns = useCallback(async () => {
    try {
      const r = await fetch(`${API}/runs`);
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const d = await r.json();
      setTraining(d.training ?? []);
      if (d.runs?.length) {
        setRuns(d.runs);
        setIsDemo(false);
      } else {
        setRuns(DEMO);
        setIsDemo(true);
      }
      setError(null);
    } catch {
      setError('Could not reach the API, showing saved results.');
      setRuns(DEMO);
      setIsDemo(true);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadRuns();
  }, [loadRuns]);

  // While a run is in progress, refresh every 5 seconds so the table updates itself.
  useEffect(() => {
    if (training.length === 0) return;
    const id = setInterval(loadRuns, 5000);
    return () => clearInterval(id);
  }, [training, loadRuns]);

  async function startTraining(key: string, label: string) {
    setMessage(null);
    try {
      const send = (code: string) =>
        fetch(`${API}/train`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'X-Access-Code': code },
          body: JSON.stringify({ strategy: key, epochs }),
        });
      let r = await send(localStorage.getItem('access_code') ?? '');
      if (r.status === 401) {
        const code = window.prompt('Enter the access code') ?? '';
        localStorage.setItem('access_code', code);
        r = await send(code);
      }
      const d = await r.json().catch(() => null);
      if (!r.ok) throw new Error(d?.detail ?? `Request failed (${r.status})`);
      setMessage(`Started ${label} for ${epochs} epoch(s).`);
      loadRuns();
    } catch (e) {
      setMessage(e instanceof Error ? e.message : 'Could not start training.');
    }
  }

  const best = runs.reduce((b, r) => (r.val_f1 > b.val_f1 ? r : b), runs[0]);
  const insight = `Best: ${best.strategy} (val F1 ${best.val_f1.toFixed(2)}) trained in ${best.training_time_min} min updating ${best.trainable_params} params.`;
  const busy = training.length > 0;

  return (
    <main className="min-h-screen bg-gray-50 p-8 text-gray-800">
      <h1 className="text-2xl font-bold mb-1">Fine-Tuning Dashboard</h1>
      <p className="text-sm text-gray-500 mb-6">
        {loading ? 'Loading from MLflow…' : isDemo ? 'Saved results (no live runs found)' : `${runs.length} runs · MLflow`}
      </p>
      {error && <p className="text-sm text-red-500 mb-4">{error}</p>}

      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 mb-8">
        {[
          { label: 'Best Val F1', value: best.val_f1.toFixed(2), sub: best.strategy },
          { label: 'Lowest Loss', value: Math.min(...runs.map((r) => r.train_loss)).toFixed(2), sub: 'train loss' },
          { label: 'Fastest Run', value: `${Math.min(...runs.map((r) => r.training_time_min))}m`, sub: 'training time' },
        ].map((s) => (
          <div key={s.label} className="bg-white rounded-2xl p-5 border shadow-sm">
            <p className="text-xs text-gray-500 uppercase tracking-wider">{s.label}</p>
            <p className="text-3xl font-bold mt-1">{s.value}</p>
            <p className="text-xs text-gray-400 mt-1">{s.sub}</p>
          </div>
        ))}
      </div>

      <div className="bg-white rounded-2xl border shadow-sm overflow-hidden mb-8">
        <table className="w-full text-sm">
          <thead className="bg-gray-50 border-b">
            <tr>
              {['Strategy', 'Val F1', 'Train Loss', 'Time (min)', 'Params'].map((h) => (
                <th key={h} className="text-left px-4 py-3 text-xs font-semibold text-gray-500 uppercase tracking-wider">
                  {h}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {runs.map((r, i) => (
              <tr key={i} className={`border-b last:border-0 ${r.strategy === best.strategy ? 'bg-blue-50' : ''}`}>
                <td className="px-4 py-3 font-medium">{r.strategy}</td>
                <td className="px-4 py-3"><MiniBar value={r.val_f1} max={1} color="bg-green-500" /></td>
                <td className="px-4 py-3"><MiniBar value={r.train_loss} max={1} color="bg-red-400" /></td>
                <td className="px-4 py-3 text-gray-600">{r.training_time_min}</td>
                <td className="px-4 py-3 text-gray-500 font-mono text-xs">{r.trainable_params}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="bg-white rounded-2xl border shadow-sm p-5 mb-8">
        <div className="flex flex-wrap items-center gap-3">
          <p className="text-sm font-semibold mr-2">Start a new run</p>
          <label className="text-sm text-gray-600 flex items-center gap-2">
            Epochs
            <select
              value={epochs}
              onChange={(e) => setEpochs(Number(e.target.value))}
              disabled={busy}
              className="border rounded-lg px-2 py-1"
            >
              {[1, 2, 3, 4, 5].map((n) => (
                <option key={n} value={n}>{n}</option>
              ))}
            </select>
          </label>
          {STRATEGIES.map((s) => (
            <button
              key={s.key}
              onClick={() => startTraining(s.key, s.label)}
              disabled={busy}
              className="px-4 py-2 rounded-xl text-sm font-medium bg-blue-600 text-white hover:bg-blue-700 disabled:bg-gray-300 disabled:cursor-not-allowed transition"
            >
              Train {s.label}
            </button>
          ))}
        </div>
        {busy && (
          <p className="text-sm text-amber-600 mt-3">
            Training {training.join(', ')}… the table refreshes automatically when it finishes.
          </p>
        )}
        {message && <p className="text-sm text-gray-600 mt-3">{message}</p>}
      </div>

      <div className="bg-blue-50 border border-blue-200 rounded-2xl p-4">
        <p className="text-sm font-semibold text-blue-800 mb-1">💡 Key insight</p>
        <p className="text-sm text-blue-700">{insight}</p>
      </div>
    </main>
  );
}