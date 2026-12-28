/** Client-side Life snapshot model shared by Remote transport and panel projection. */

import type {} from '@taiji/dsh-api-life-controller/remote'
import { RemoteError, type RemoteFailure, type RemoteResult, type TypertClientRemote } from '@taiji/dsh-typert-protocol'
import type {
  LifeActionRequest,
  LifeActivateRequest,
  LifeConsolidateRequest,
  LifeControlValue,
  LifeDeleteCheckpointRequest,
  LifeDeleteDatasetRequest,
  LifeDeleteKnowledgeRequest,
  LifeResumeCheckpointRequest,
  LifeSnapshot,
  LifeTrainStartRequest,
  LifeUploadDatasetRequest,
  LifeUploadKnowledgeRequest,
  LifeV8ActivateRequest,
  LifeV8PrepareCorpusRequest,
  LifeV8StartTrainingRequest,
} from '../types.ts'

/** Complete generated `ctx.remote.life` namespace. */
export type LifeRemote = TypertClientRemote['life']

/** Immutable Client Life state. */
export interface LifeSnapshotState {
  /** Latest snapshot, absent before the first frame. */
  readonly snapshot: LifeSnapshot | undefined
  /** Arrival lifecycle of the state. */
  readonly state: 'loading' | 'ready' | 'error'
  /** Terminal stream failure, absent while the stream is healthy. */
  readonly error: RemoteFailure | null
}

/** State operations emitted by a decoded Life follow generation. */
export interface LifeStreamSink {
  /** Replace all state from the generation baseline. */
  replaceBaseline(snapshot: LifeSnapshot): void
  /** Replace the snapshot with a later observation. */
  replaceSnapshot(snapshot: LifeSnapshot): void
  /** Publish a terminal stream failure without discarding the last snapshot. */
  handleStreamFailure(error: unknown): void
}

/**
 * Owns the Client Life projection: the latest snapshot stays addressable
 * through one identity-stable state object, so a renderer can subscribe with
 * `useSyncExternalStore` and never loop on a freshly built value.
 */
export class ClientLifeModel implements LifeStreamSink {
  private current: LifeSnapshotState = { snapshot: undefined, state: 'loading', error: null }
  private readonly listeners = new Set<() => void>()

  /** @param remote - generated Client Remote face for the life namespace. */
  constructor(private readonly remote: LifeRemote) {}

  /**
   * Read the identity-stable current state.
   * @returns the current snapshot state.
   */
  getSnapshot(): LifeSnapshotState {
    return this.current
  }

  /**
   * Subscribe to state changes.
   * @param listener - invalidation callback.
   * @returns unsubscribe function.
   */
  subscribe(listener: () => void): () => void {
    this.listeners.add(listener)
    return () => { this.listeners.delete(listener) }
  }

  replaceBaseline(snapshot: LifeSnapshot): void {
    this.install({ snapshot, state: 'ready', error: null })
  }

  replaceSnapshot(snapshot: LifeSnapshot): void {
    this.install({ snapshot, state: 'ready', error: null })
  }

  handleStreamFailure(error: unknown): void {
    this.install({ ...this.current, state: 'error', error: failureOf(error) })
  }

  /**
   * Read one snapshot over the wire and reflect it into this model.
   * @param signal - caller lifetime.
   * @returns the snapshot or the Host failure.
   */
  async read(signal?: AbortSignal): Promise<RemoteResult<LifeSnapshot>> {
    const result = await this.remote.snapshot(signal)
    if (!result.ok) {
      this.handleStreamFailure(result.error)
      return result
    }
    this.replaceSnapshot(result.value.snapshot)
    return { ok: true, value: result.value.snapshot }
  }

  /**
   * Start a training run. The Host's verb takes no caller lifetime: the run is
   * accepted or refused as a whole, and its progress arrives through `follow`.
   * @param request - run parameters.
   * @returns the runtime's acceptance message or the Host failure.
   */
  trainStart(request: LifeTrainStartRequest): Promise<RemoteResult<LifeControlValue>> {
    return this.remote.trainStart(request)
  }

  /**
   * Continue training from a saved checkpoint. Same acceptance shape as
   * `trainStart`: the run is accepted or refused as a whole, and its progress
   * — corpus-drift warnings included — arrives through `follow`.
   * @param request - checkpoint name and optional datasets and tick cap.
   * @returns the runtime's acceptance message or the Host failure.
   */
  trainResumeCheckpoint(request: LifeResumeCheckpointRequest): Promise<RemoteResult<LifeControlValue>> {
    return this.remote.trainResumeCheckpoint(request)
  }

  /**
   * Pause the running training.
   * @param signal - caller lifetime.
   * @returns the runtime's message or the Host failure.
   */
  trainPause(signal?: AbortSignal): Promise<RemoteResult<LifeControlValue>> {
    return this.remote.trainPause(signal)
  }

  /**
   * Resume a paused training.
   * @param signal - caller lifetime.
   * @returns the runtime's message or the Host failure.
   */
  trainResume(signal?: AbortSignal): Promise<RemoteResult<LifeControlValue>> {
    return this.remote.trainResume(signal)
  }

  /**
   * Stop the running training.
   * @param signal - caller lifetime.
   * @returns the runtime's message or the Host failure.
   */
  trainStop(signal?: AbortSignal): Promise<RemoteResult<LifeControlValue>> {
    return this.remote.trainStop(signal)
  }

  /**
   * Force-release the training lock.
   * @param signal - caller lifetime.
   * @returns the runtime's message or the Host failure.
   */
  trainReset(signal?: AbortSignal): Promise<RemoteResult<LifeControlValue>> {
    return this.remote.trainReset(signal)
  }

  /**
   * Upload one dataset file into the runtime's data directory.
   * @param request - file name and the file's bytes as base64.
   * @param signal - caller lifetime.
   * @returns the runtime's message or the Host failure.
   */
  uploadDataset(request: LifeUploadDatasetRequest, signal?: AbortSignal): Promise<RemoteResult<LifeControlValue>> {
    return this.remote.uploadDataset(request, signal)
  }

  /**
   * Delete one dataset file from the runtime's data directory.
   * @param request - POSIX path relative to the data directory.
   * @param signal - caller lifetime.
   * @returns the runtime's acknowledgement or the Host failure.
   */
  deleteDataset(request: LifeDeleteDatasetRequest, signal?: AbortSignal): Promise<RemoteResult<LifeControlValue>> {
    return this.remote.deleteDataset(request, signal)
  }

  /**
   * Delete one checkpoint; the runtime refuses the active and configured ones.
   * @param request - file name inside the checkpoint directory.
   * @param signal - caller lifetime.
   * @returns the runtime's message or the Host failure.
   */
  deleteCheckpoint(request: LifeDeleteCheckpointRequest, signal?: AbortSignal): Promise<RemoteResult<LifeControlValue>> {
    return this.remote.deleteCheckpoint(request, signal)
  }

  /**
   * Upload one knowledge document into the runtime's document directory.
   * @param request - file name and the file's bytes as base64.
   * @param signal - caller lifetime.
   * @returns the runtime's message or the Host failure.
   */
  uploadKnowledge(request: LifeUploadKnowledgeRequest, signal?: AbortSignal): Promise<RemoteResult<LifeControlValue>> {
    return this.remote.uploadKnowledge(request, signal)
  }

  /**
   * Delete one knowledge document.
   * @param request - file name inside the document directory.
   * @param signal - caller lifetime.
   * @returns the runtime's acknowledgement or the Host failure.
   */
  deleteKnowledge(request: LifeDeleteKnowledgeRequest, signal?: AbortSignal): Promise<RemoteResult<LifeControlValue>> {
    return this.remote.deleteKnowledge(request, signal)
  }

  /**
   * Run one native sleep consolidation pass.
   * @param request - pass parameters.
   * @param signal - caller lifetime.
   * @returns the runtime's pass report message or the Host failure.
   */
  consolidate(request: LifeConsolidateRequest, signal?: AbortSignal): Promise<RemoteResult<LifeControlValue>> {
    return this.remote.consolidate(request, signal)
  }

  /**
   * Answer later turns from a platform-owned checkpoint (empty id = built-in).
   * @param request - checkpoint name inside the runtime's checkpoint directory.
   * @param signal - caller lifetime.
   * @returns the runtime's message or the Host failure.
   */
  activateCheckpoint(request: LifeActivateRequest, signal?: AbortSignal): Promise<RemoteResult<LifeControlValue>> {
    return this.remote.activateCheckpoint(request, signal)
  }

  /**
   * Start the Legacy life scheduler.
   * @param signal - caller lifetime.
   * @returns the runtime's message or the Host failure.
   */
  lifeStart(signal?: AbortSignal): Promise<RemoteResult<LifeControlValue>> {
    return this.remote.lifeStart(signal)
  }

  /**
   * Stop the Legacy life scheduler.
   * @param signal - caller lifetime.
   * @returns the runtime's message or the Host failure.
   */
  lifeStop(signal?: AbortSignal): Promise<RemoteResult<LifeControlValue>> {
    return this.remote.lifeStop(signal)
  }

  /**
   * Force one Legacy life activity.
   * @param request - activity and reason.
   * @param signal - caller lifetime.
   * @returns the runtime's message or the Host failure.
   */
  lifeAction(request: LifeActionRequest, signal?: AbortSignal): Promise<RemoteResult<LifeControlValue>> {
    return this.remote.lifeAction(request, signal)
  }

  /**
   * Deduplicate, decontaminate against frozen rulers, and pack raw datasets for V8 Stage-1.
   * @param request - dataset selection, validation strategy, and optional auto-train config.
   * @param signal - caller lifetime.
   * @returns the runtime's message or the Host failure.
   */
  prepareV8Corpus(request: LifeV8PrepareCorpusRequest, signal?: AbortSignal): Promise<RemoteResult<LifeControlValue>> {
    return this.remote.prepareV8Corpus(request, signal)
  }

  /**
   * Start a managed local Taiji V8 Stage-1 training run (CPU or CUDA).
   * @param request - pack or bin paths, compute device/precision, and hyperparameters.
   * @param signal - caller lifetime.
   * @returns the runtime's message or the Host failure.
   */
  startV8Training(request: LifeV8StartTrainingRequest, signal?: AbortSignal): Promise<RemoteResult<LifeControlValue>> {
    return this.remote.startV8Training(request, signal)
  }

  /**
   * Pause the active local V8 Stage-1 training run.
   * @param signal - caller lifetime.
   * @returns the runtime's message or the Host failure.
   */
  pauseV8Training(signal?: AbortSignal): Promise<RemoteResult<LifeControlValue>> {
    return this.remote.pauseV8Training(signal)
  }

  /**
   * Resume a paused local V8 Stage-1 training run.
   * @param signal - caller lifetime.
   * @returns the runtime's message or the Host failure.
   */
  resumeV8Training(signal?: AbortSignal): Promise<RemoteResult<LifeControlValue>> {
    return this.remote.resumeV8Training(signal)
  }

  /**
   * Gracefully stop the active local V8 Stage-1 training run.
   * @param signal - caller lifetime.
   * @returns the runtime's message or the Host failure.
   */
  stopV8Training(signal?: AbortSignal): Promise<RemoteResult<LifeControlValue>> {
    return this.remote.stopV8Training(signal)
  }

  /**
   * Activate a trained Taiji V8 living checkpoint.
   * @param request - project-relative checkpoint path and optional device/subjectId.
   * @param signal - caller lifetime.
   * @returns the runtime's message or the Host failure.
   */
  activateV8Checkpoint(request: LifeV8ActivateRequest, signal?: AbortSignal): Promise<RemoteResult<LifeControlValue>> {
    return this.remote.activateV8Checkpoint(request, signal)
  }

  /** Swap the state object once, then wake every subscriber. */
  private install(next: LifeSnapshotState): void {
    this.current = next
    for (const listener of this.listeners) listener()
  }
}

/**
 * Normalize a thrown or returned failure into the Remote failure shape.
 * @param error - whatever a call rejected or returned as its failure.
 * @returns the Remote failure carrying its stable code and message.
 */
export function failureOf(error: unknown): RemoteFailure {
  if (typeof error === 'object' && error !== null && 'code' in error && 'message' in error) {
    return error as RemoteFailure
  }
  return new RemoteError('life/stream-failed', error instanceof Error ? error.message : String(error), {
    reason: error instanceof Error ? error.message : String(error),
  })
}
