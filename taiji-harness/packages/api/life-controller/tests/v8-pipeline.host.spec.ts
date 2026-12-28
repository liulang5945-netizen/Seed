/** V8 Stage-1 closed-loop pipeline: snapshot projection, verbs, validation, and 404 compatibility. */
import { afterEach, describe, expect, it } from 'vitest'
import { Context } from '@taiji/cordis'
import { RemoteError } from '@taiji/dsh-typert-protocol'
import LifeController from '../src/index.ts'
import { closeMockRuntimes, mockLifeRuntime, type MockLifeRuntime } from './mock-runtime.ts'

const roots: Context[] = []

afterEach(async () => {
  await Promise.all(roots.splice(0).map(ctx => ctx.fiber.dispose()))
  await closeMockRuntimes()
})

interface Harness {
  readonly controller: LifeController
  readonly runtime: MockLifeRuntime
}

async function harness(): Promise<Harness> {
  const runtime = await mockLifeRuntime()
  const ctx = new Context()
  roots.push(ctx)
  const dispose = (): void => {}
  ctx.provide('typert', {
    lookups: { configure: () => dispose },
    contexts: { configureHost: () => dispose },
  } as never)
  const controller = new LifeController(ctx, {
    baseURL: runtime.url,
    pollIntervalMs: 250,
    activePollIntervalMs: 250,
    requestTimeoutMs: 2_000,
    maxCheckpoints: 5,
  })
  return { controller, runtime }
}

const SAMPLE_V8_STATUS = {
  schema: 'taiji-v8-pipeline-v1',
  hardware: {
    cpu_cores: 12,
    ram_gb: 32,
    cuda_available: true,
    gpu_name: 'NVIDIA L4',
    vram_gb: 22.0,
    cuda_capability: '8.9',
    cuda_bf16_supported: true,
    cuda_tf32_supported: true,
    cpu_bf16_supported: false,
    recommended_device: 'cuda',
    presets: {
      cpu: { device: 'cpu', precision: 'fp32', bf16: false, tf32: false, threads: 11, batch_size: 4, seq_len: 256, steps: 1000, eval_every: 50, val_batches: 4, lr: 3e-4, min_lr: 3e-5, warmup_steps: 50 },
      cuda: { device: 'cuda', precision: 'bf16', bf16: true, tf32: true, threads: 0, batch_size: 48, seq_len: 1024, steps: 4000, eval_every: 100, val_batches: 8, lr: 2e-4, min_lr: 2e-5, warmup_steps: 150 },
    },
  },
  frozen_rulers: [{ path: 'v12_1_balanced_zh/val_v12_1_balanced_zh.bin', name: 'val_v12_1_balanced_zh.bin', size_bytes: 3998276, token_count: 1999138, modified_utc: '2026-12-23T00:00:00Z' }],
  packs: [{
    pack_id: 'pack-1',
    name: 'demo',
    created_at_utc: '2026-12-28T09:00:00Z',
    source_datasets: ['raw.jsonl'],
    val_mode: 'reuse_frozen',
    train_bin: 'v8_packs/pack-1/train.bin',
    val_bin: 'v12_1_balanced_zh/val_v12_1_balanced_zh.bin',
    train_bytes: 2048,
    val_bytes: 3998276,
    train_tokens: 1024,
    val_tokens: 1999138,
    frozen_rulers_checked: ['v12_1_balanced_zh/val_v12_1_balanced_zh.bin'],
    val_ctrl_disjoint_seq256: true,
    val_ctrl_disjoint_seq512: true,
    deletable: true,
    stats: {
      raw_docs: 10,
      dropped_short: 0,
      dropped_noise: 1,
      dropped_eval_prompt: 1,
      dropped_val_leak_exact: 1,
      dropped_val_leak_prefix: 0,
      dropped_train_dup_exact: 1,
      dropped_train_dup_prefix: 0,
      kept_train_docs: 6,
      kept_val_docs: 200,
      train_tokens: 1024,
      val_tokens: 1999138,
    },
  }],
  prepare_job: null,
  run: null,
  checkpoints: [{ path: 'data/v8_runs/r1/best_v8.pt', name: 'best_v8.pt', group: 'v8_runs/r1', size_bytes: 1024, mtime_epoch: 1760000000 }],
  runtime: { active: false, name: '', checkpoint_path: '', parameters: 0 },
}

describe('LifeController V8 closed-loop pipeline', () => {
  it('omits v8Pipeline cleanly without polluting unavailable when runtime answers 404', async () => {
    const { controller, runtime } = await harness()
    runtime.controlReplies.set('/api/train/v8/status', { status: 404 })

    const { snapshot } = await controller.snapshot(new AbortController().signal)

    expect(snapshot.v8Pipeline).toBeUndefined()
    expect(snapshot.unavailable).toEqual([])
  })

  it('projects v8Pipeline and taiji-v8 living homeostasis status cleanly', async () => {
    const { controller, runtime } = await harness()
    runtime.controlReplies.set('/api/train/v8/status', { status: 200, body: SAMPLE_V8_STATUS })
    runtime.runtimeStatus = {
      ...runtime.runtimeStatus,
      life: {
        status: 'taiji-v8',
        is_running: true,
        mode: 'v8_living',
        tick: 9,
        needs: { novelty: 15, consolidation: 20 },
        drives: { novelty_pressure: 15, consolidation_pressure: 20 },
      },
    }

    const { snapshot } = await controller.snapshot(new AbortController().signal)

    expect(snapshot.source).toBe('native')
    expect(snapshot.life?.native?.mode).toBe('v8_living')
    expect(snapshot.v8Pipeline?.hardware.gpuName).toBe('NVIDIA L4')
    expect(snapshot.v8Pipeline?.hardware.cudaBf16Supported).toBe(true)
    expect(snapshot.v8Pipeline?.packs[0]?.packId).toBe('pack-1')
    expect(snapshot.v8Pipeline?.checkpoints[0]?.path).toBe('data/v8_runs/r1/best_v8.pt')
  })

  it('validates and forwards prepare, start, pause, resume, stop, and activate verbs', async () => {
    const { controller, runtime } = await harness()
    const signal = new AbortController().signal

    await expect(controller.prepareV8Corpus({ datasets: [] }, signal)).rejects.toBeInstanceOf(RemoteError)
    await expect(controller.prepareV8Corpus({ datasets: ['../bad.jsonl'] }, signal)).rejects.toBeInstanceOf(RemoteError)
    await expect(controller.startV8Training({ device: 'cuda', steps: 10 }, signal)).rejects.toBeInstanceOf(RemoteError)
    await expect(controller.activateV8Checkpoint({ checkpointPath: '../escape.pt' }, signal)).rejects.toBeInstanceOf(RemoteError)

    await expect(controller.prepareV8Corpus({
      datasets: ['incoming.jsonl'],
      valMode: 'reuse_frozen',
      frozenValBin: 'v12_1_balanced_zh/val_v12_1_balanced_zh.bin',
      autoTrain: { device: 'cpu', precision: 'fp32', steps: 200 },
    }, signal)).resolves.toBeDefined()
    expect(runtime.requests.find(r => r.path === '/api/train/v8/prepare_corpus')?.body).toMatchObject({
      datasets: ['incoming.jsonl'],
      val_mode: 'reuse_frozen',
      sync: false,
      auto_train: { device: 'cpu', precision: 'fp32', steps: 200 },
    })

    await expect(controller.startV8Training({
      packId: 'pack-1',
      device: 'cuda',
      precision: 'auto',
      steps: 500,
    }, signal)).resolves.toBeDefined()
    expect(runtime.requests.find(r => r.path === '/api/train/v8/start')?.body).toMatchObject({
      pack_id: 'pack-1',
      device: 'cuda',
      precision: 'auto',
      steps: 500,
    })

    await expect(controller.pauseV8Training(signal)).resolves.toBeDefined()
    await expect(controller.resumeV8Training(signal)).resolves.toBeDefined()
    await expect(controller.stopV8Training(signal)).resolves.toBeDefined()
    runtime.controlReplies.set('/api/taiji/ops/v8/activate', {
      status: 200,
      body: { status: 'ok', runtime: { active: true } },
    })
    await expect(controller.activateV8Checkpoint({
      checkpointPath: 'data/v8_runs/r1/best_v8.pt',
      device: 'cpu',
    }, signal)).resolves.toBeDefined()

    expect(runtime.requests.find(r => r.path === '/api/taiji/ops/v8/activate')?.body).toEqual({
      checkpoint_path: 'data/v8_runs/r1/best_v8.pt',
      device: 'cpu',
    })
  })
})
