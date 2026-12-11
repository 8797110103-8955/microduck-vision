import * as commands from "../../../generated/types";
import type { TrainingProvenance } from "../../../generated/types";
import { useIntervalFn, useRafFn, useStorage } from "@vueuse/core";
import {
  computed,
  defineComponent,
  onMounted,
  onScopeDispose,
  reactive,
  ref,
  shallowRef,
  toRaw,
  watch,
} from "vue";
import { useDesktopStore } from "../../store";
import { inputForPolicy } from "../../policy-input";
import { Checkbox } from "../../components/checkbox";
import { Select } from "../../components/select";
import { ScrollArea } from "../../components/scroll-area";
import { showMessage } from "../../components/message";
import { SceneStage } from "../scene-stage";
import { useTaskConfiguration } from "./task-configuration";
import style from "./style.module.scss";

function isBaseline(recipe: string | undefined, experimentId: string, method?: string) {
  return !!recipe && (method === recipe || experimentId.toLowerCase().startsWith(`${recipe}-`));
}

function inputValue(event: Event) {
  return event.currentTarget instanceof HTMLInputElement ? event.currentTarget.value : "";
}

function selectValue(select: HTMLSelectElement, previous: string) {
  if (!select.value) {
    select.value = previous;
    return previous;
  }
  return select.value;
}

function recordingSlug(recordingId: string, clipName?: string, suffix?: string | null) {
  const prefix = recordingId.replace(/(?:-\d+){4}$/, "");
  const name = prefix === recordingId ? (clipName?.split(" · ")[0] ?? prefix) : prefix;
  const slug = name
    .toLowerCase()
    .normalize("NFKD")
    .replace(/\p{Mark}/gu, "")
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
  return (suffix && slug.endsWith(suffix) ? slug.slice(0, -suffix.length) : slug) || "teacher";
}

function uniqueExperimentId(prefix: string, existing: ReadonlySet<string>) {
  let id: string;
  do {
    id = `${prefix}-${crypto.randomUUID().slice(0, 7)}`;
  } while (existing.has(id));
  return id;
}

function recordedParameters(source: TrainingProvenance) {
  return {
    num_envs: String(source.numEnvs),
    iterations: String(source.iterations),
    seed: String(source.seed),
  };
}

export const TrainingPage = defineComponent(() => {
  const store = useDesktopStore();
  const progress = computed(() => store.state.training);
  const task = ref("");
  const tasks = computed(() => store.state.trainingTasks ?? []);
  const taskById = (id: string) => tasks.value.find(({ taskId }) => taskId === id);
  const selectedTask = computed(() => taskById(task.value));
  const sourceField = computed(() => selectedTask.value?.source);
  const recordingSource = computed(() =>
    sourceField.value?.kind === "recording" ? sourceField.value : null,
  );
  const scriptSource = computed(() =>
    sourceField.value?.kind === "script" ? sourceField.value : null,
  );
  const configurationState = useTaskConfiguration(() => task.value);
  const taskParameters = computed(() => configurationState.configuration.value?.parameters ?? []);
  const numericParameters = computed(() =>
    taskParameters.value.filter(
      ({ label, flag, kind }) => label && flag && (kind === "integer" || kind === "number"),
    ),
  );
  const sourceScript = useStorage(() => scriptSource.value?.storageKey ?? "", "", undefined, {
    writeDefaults: false,
  });
  const selectedMachine = computed(() =>
    store.state.virtualMachines.find(
      (machine) => machine.id === store.state.selectedVirtualMachine,
    ),
  );
  const taskSourceModels = ref<string[]>([]);
  const sourceNoticeClosed = ref(false);
  watch(task, async (id, _, onCleanup) => {
    taskSourceModels.value = [];
    sourceNoticeClosed.value = false;
    if (!id) return;
    let current = true;
    onCleanup(() => {
      current = false;
    });
    const sources = await commands.trainingTaskSources(id).catch(() => null);
    if (current && sources) {
      taskSourceModels.value = [
        ...new Set(sources.recordings.flatMap(({ modelKinds }) => modelKinds)),
      ].filter((model) => model !== "unknown");
    }
  });
  const taskSourceWarning = computed(() => {
    const target = selectedMachine.value?.modelKind;
    const different = taskSourceModels.value.filter((model) => model !== target);
    if (sourceNoticeClosed.value || !target || !different.length) return null;
    return `最近归档的录制机型 ${different.map((model) => model.toUpperCase()).join("、")} 与目标机型 ${target.toUpperCase()} 不同，训练时会转换输入。`;
  });
  const rounds = ref<Awaited<ReturnType<typeof commands.trainingRounds>>>([]);
  const loadingRounds = ref(true);
  const loadedRounds = ref(false);
  const loadingStatus = ref(true);
  const roundsError = ref<string | null>(null);
  const enteredExperimentId = ref<string | null>(null);
  const replaceExperiment = ref(true);
  const baselineOpen = ref(false);
  const publicationOpen = ref(false);
  const publicationTaskId = ref("");
  const previewMachineId = ref("");
  const baselineHistory = computed(() => baselineOpen.value && !publicationOpen.value);
  const histories = reactive({
    training: { experimentId: "", runId: "" },
    baseline: { experimentId: "", runId: "" },
    publication: { experimentId: "", runId: "" },
  });
  const currentHistory = computed(() =>
    publicationOpen.value
      ? histories.publication
      : baselineOpen.value
        ? histories.baseline
        : histories.training,
  );
  const initializationChoice = ref<
    | "fresh"
    | NonNullable<Parameters<typeof commands.trainingStart>[0]["initialization"]>["mode"]
    | null
  >(null);
  const publicationName = ref<string | null>(null);
  const publicationTargets = ref<Awaited<ReturnType<typeof commands.trainingPublicationTargets>>>(
    [],
  );
  const publicationTargetId = ref("");
  const loadingPublicationTargets = ref(false);
  let publicationTargetsEpoch = 0;
  const resetNormalization = ref(false);
  const publishing = ref(false);
  const addingTemporary = ref(false);
  const previewing = ref(false);
  const candidatePreview = shallowRef<Awaited<ReturnType<typeof commands.trainingPreview>>>();
  const candidateIndex = ref(0);
  const checkpointChoice = ref("");
  const startChoice = ref("");
  let previewEpoch = 0;
  let playbackStarted: number | undefined;
  const playback = useRafFn(
    () => {
      const preview = candidatePreview.value;
      if (!preview) return;
      const timestamp = performance.now();
      playbackStarted ??= timestamp;
      candidateIndex.value = Math.min(
        Math.floor((timestamp - playbackStarted) / preview.sampleIntervalMs),
        preview.frames.length - 1,
      );
      if (candidateIndex.value === preview.frames.length - 1) playback.pause();
    },
    { immediate: false },
  );
  const candidateFrame = computed(() => {
    const preview = candidatePreview.value;
    const frame = preview?.frames[candidateIndex.value];
    return frame && preview ? { ...frame, previewScene: preview.scene } : undefined;
  });
  const previewSummary = computed(() => {
    const report = candidatePreview.value?.report;
    if (!report) return "";
    const seconds = report.seconds?.toFixed(1) ?? "—";
    if (publicationWorkflow.value)
      return `预览 ${seconds} 秒，执行 ${report.policySteps} 步 ONNX 推理`;
    const forward = report.displacementM[0]?.toFixed(2) ?? "—";
    const upright =
      report.uprightFraction == null ? "—" : `${(report.uprightFraction * 100).toFixed(0)}%`;
    return `预览 ${seconds} 秒，前向位移 ${forward} 米，直立占比 ${upright}`;
  });
  const publicationMessage = ref("");
  const taskRounds = computed(() =>
    rounds.value.filter(
      (round) => round.record.taskId === task.value && (round.progress || round.checkpoints.length),
    ),
  );
  const matchesMachine = (round: (typeof rounds.value)[number]) => {
    const machine = selectedMachine.value;
    const model = round.progress?.metadata.modelKind ?? round.previewModelKind;
    return (
      !!machine &&
      (model
        ? machine.modelKind === model
        : round.progress?.metadata.servoProfile === machine.servoModel)
    );
  };
  const publicationTasks = computed(() => [
    ...new Set(
      rounds.value.filter((round) => round.checkpoints.length).map(({ record }) => record.taskId),
    ),
  ]);
  const visibleRounds = computed(() =>
    publicationOpen.value
      ? rounds.value.filter(
          (round) => round.record.taskId === publicationTaskId.value && round.checkpoints.length,
        )
      : baselineOpen.value
        ? taskRounds.value
        : taskRounds.value.filter(
            (round) =>
              !isBaseline(
                selectedTask.value?.baseline?.recipe,
                round.record.experimentId,
                round.progress?.metadata.deepmimic?.trainingMethod,
              ),
          ),
  );
  const experimentIds = computed(() => [
    ...new Set(visibleRounds.value.map((round) => round.record.experimentId)),
  ]);
  const selectedExperimentId = computed(() =>
    experimentIds.value.includes(currentHistory.value.experimentId)
      ? currentHistory.value.experimentId
      : baselineHistory.value
        ? ""
        : (visibleRounds.value.find(matchesMachine)?.record.experimentId ??
          experimentIds.value[0] ??
          ""),
  );
  const historyRounds = computed(() =>
    visibleRounds.value
      .filter((round) => round.record.experimentId === selectedExperimentId.value)
      .toSorted((a, b) => b.record.round - a.record.round),
  );
  const selectedRound = computed(
    () =>
      historyRounds.value.find((round) => round.record.runId === currentHistory.value.runId) ??
      historyRounds.value.find(matchesMachine) ??
      historyRounds.value[0],
  );
  const selectedCheckpoint = computed(() => selectedRound.value?.checkpoints.at(-1));
  const parentCheckpoint = computed(() =>
    selectedRound.value && matchesMachine(selectedRound.value)
      ? selectedCheckpoint.value
      : undefined,
  );
  watch(parentCheckpoint, (checkpoint) => {
    if (!checkpoint && initializationChoice.value !== "fresh") initializationChoice.value = null;
  });
  const previewCheckpoint = computed(
    () =>
      selectedRound.value?.checkpoints.find(
        (checkpoint) => checkpoint.id === checkpointChoice.value,
      ) ?? selectedCheckpoint.value,
  );
  const previewModelKind = computed(() => selectedRound.value?.previewModelKind);
  const publicationTask = computed(() => taskById(publicationTaskId.value));
  const publicationWorkflow = computed(
    () =>
      publicationTask.value?.recordedPreview ??
      (!!previewModelKind.value || !!selectedRound.value?.previewError),
  );
  const previewStarts = computed(() => selectedRound.value?.previewStarts ?? []);
  const previewStart = computed(
    () =>
      previewStarts.value.find((start) => start.id === startChoice.value) ?? previewStarts.value[0],
  );
  const previewMachines = computed(() => {
    const model = selectedRound.value?.progress?.metadata.modelKind ?? previewModelKind.value;
    const motor = selectedRound.value?.progress?.metadata.servoProfile;
    return store.state.virtualMachines.filter((machine) =>
      model ? machine.modelKind === model : !motor || machine.servoModel === motor,
    );
  });
  const previewMachine = computed(
    () =>
      previewMachines.value.find(({ id }) => id === previewMachineId.value) ??
      previewMachines.value.find(({ id }) => id === selectedMachine.value?.id) ??
      previewMachines.value[0],
  );
  const canPreview = computed(
    () =>
      !!previewCheckpoint.value &&
      !!previewMachine.value &&
      !selectedRound.value?.previewError &&
      (!publicationWorkflow.value || !!previewStart.value),
  );
  const canPublish = computed(
    () => !publicationWorkflow.value && !previewModelKind.value && !!previewCheckpoint.value,
  );
  const compatiblePublicationTargets = computed(() =>
    publicationTargets.value.filter(
      (target) => target.servoModel === selectedRound.value?.progress?.metadata.servoProfile,
    ),
  );
  const initializationMode = computed(() => {
    const round = selectedRound.value;
    const active = progress.value;
    if (
      round &&
      active?.runId === round.record.runId &&
      (active.phase === "starting" || active.phase === "running")
    )
      return round.record.initialization?.mode ?? "fresh";
    return initializationChoice.value ?? (parentCheckpoint.value ? "resume" : "fresh");
  });
  const usedExperimentIds = computed(
    () => new Set(rounds.value.map((round) => round.record.experimentId.toLowerCase())),
  );
  const newExperimentId = computed(
    () => enteredExperimentId.value?.trim() || defaultExperimentId.value,
  );
  const sameNameRounds = computed(() =>
    rounds.value.filter(
      (round) => round.record.experimentId.toLowerCase() === newExperimentId.value.toLowerCase(),
    ),
  );
  const canReplaceExperiment = computed(
    () =>
      sameNameRounds.value.length > 0 &&
      sameNameRounds.value.every(
        (round) => round.record.taskId === task.value && matchesMachine(round),
      ),
  );
  const experimentConflict = computed(() =>
    sameNameRounds.value.length === 0
      ? null
      : !canReplaceExperiment.value
        ? "训练 ID 已被其他任务或电机使用，请更换 ID"
        : !replaceExperiment.value
          ? "训练 ID 已存在，请更换 ID 或勾选删除同名训练"
          : null,
  );
  watch([task, () => selectedMachine.value?.modelKind], ([nextTask], [previousTask]) => {
    for (const history of Object.values(histories)) {
      history.experimentId = "";
      history.runId = "";
    }
    publicationTargetId.value = "";
    if (nextTask !== previousTask) {
      enteredExperimentId.value = null;
      replaceExperiment.value = true;
    }
    if (nextTask !== previousTask || initializationChoice.value !== "fresh") {
      initializationChoice.value = null;
    }
    formEpoch++;
  });
  const taskListError = computed(() => {
    if (store.state.trainingTasksError)
      return `无法读取训练任务，请排查 Python 环境（uv、依赖和训练项目）。\n${store.state.trainingTasksError}`;
    if (store.state.trainingTasks !== null && !tasks.value.length)
      return "没有可用的桌面训练任务。";
    return null;
  });
  watch(
    tasks,
    (values) => {
      if (!values.some(({ taskId }) => taskId === task.value)) task.value = values[0]?.taskId ?? "";
    },
    { immediate: true },
  );
  const parameters = ref<Record<string, string>>({});
  let restoredIterations: string | undefined;
  watch(task, () => {
    parameters.value = {};
    restoredIterations = undefined;
  });
  const preparing = ref(false);
  const stopping = ref(false);
  const error = ref<string | null>(null);
  let baselineDefaults = { clipId: "", parameters: { ...parameters.value } };
  const baselineSettings = reactive({ ...baselineDefaults });
  const clips = ref<Awaited<ReturnType<typeof commands.recordingClips>>>([]);
  const recordings = ref<Awaited<ReturnType<typeof commands.recordingList>>>([]);
  const clipId = ref("");
  const clipError = ref<string | null>(null);
  const loadingClips = ref(false);
  const loadedClips = ref(false);
  const taskLoadError = computed(
    () =>
      taskListError.value ??
      (configurationState.error.value
        ? `无法读取任务参数。${configurationState.error.value}`
        : null),
  );
  const loadingTraining = computed(() => {
    if (taskLoadError.value) return false;
    return (
      store.state.trainingTasks === null ||
      configurationState.configuration.value?.taskId !== task.value ||
      loadingStatus.value ||
      !loadedRounds.value ||
      (!!recordingSource.value && !loadedClips.value)
    );
  });
  let alive = true;
  let clipEpoch = 0;
  let roundsEpoch = 0;
  let formEpoch = 0;
  onScopeDispose(() => {
    alive = false;
    clipEpoch++;
  });
  const policies = computed(() => store.state.policies);
  const running = computed(
    () => progress.value?.phase === "starting" || progress.value?.phase === "running",
  );
  const busy = computed(() => preparing.value || running.value);
  const availableReferences = computed(() => [
    ...clips.value.map((clip) => ({
      ...clip,
      kind: "clip" as const,
      label: `${clip.name} · 片段 · ${clip.frames} 帧`,
    })),
    ...recordings.value.map((recording) => ({
      id: `recording:${recording.id}`,
      name: recording.name,
      kind: "recording" as const,
      recording_id: recording.id,
      label: `${recording.name} · 完整录制`,
    })),
  ]);
  const selectedClip = computed(() =>
    availableReferences.value.find((item) => item.id === clipId.value),
  );
  const selectedBaselineClip = computed(() =>
    availableReferences.value.find((item) => item.id === baselineSettings.clipId),
  );
  const savedReferenceId = (
    source: NonNullable<NonNullable<typeof progress.value>["metadata"]["deepmimic"]>,
  ) =>
    source.bundleId === source.sourceRecordingId
      ? `recording:${source.sourceRecordingId}`
      : source.bundleId;
  const defaultExperimentId = computed((previous?: string) => {
    const existing = usedExperimentIds.value;
    const clip = selectedClip.value;
    const taskPrefix = selectedTask.value?.experimentPrefix ?? "experiment";
    const prefix = recordingSource.value
      ? `${taskPrefix}-${recordingSlug(clip?.recording_id ?? "", clip?.name, recordingSource.value.nameSuffix)}`
      : taskPrefix;
    return previous && previous.slice(0, -8) === prefix && !existing.has(previous.toLowerCase())
      ? previous
      : uniqueExperimentId(prefix, existing);
  });
  const referenceName = (id: string) =>
    availableReferences.value.find((item) => item.id === id)?.name ?? id;
  const defaultPublicationName = computed(() => {
    const checkpoint = previewCheckpoint.value;
    if (!checkpoint) return "";
    const hash = checkpoint.sha256.slice(0, 7);
    const round = selectedRound.value;
    const source = round?.progress?.metadata.deepmimic;
    if (!source) return `policy-${hash}`;
    const experiment = round.record.experimentId;
    const prefix = source.trainingMethod;
    if (
      experiment.toLowerCase().startsWith(`${prefix.toLowerCase()}-`) &&
      /^[a-z0-9-]+-[a-f0-9]{7}$/i.test(experiment)
    )
      return experiment;
    const clip = availableReferences.value.find(
      (candidate) => candidate.id === savedReferenceId(source),
    );
    const field = publicationTask.value?.source;
    return `${prefix}-${recordingSlug(source.sourceRecordingId, clip?.name, field?.kind === "recording" ? field.nameSuffix : null)}-${hash}`;
  });
  const chosenPublicationName = computed(
    () => publicationName.value?.trim() || defaultPublicationName.value,
  );
  const hasPublishedPolicy = (name: string) => {
    const normalized = name.toLowerCase();
    return policies.value.some(
      (policy) => policy.kind === "training" && policy.name.trim().toLowerCase() === normalized,
    );
  };
  const publicationNameExists = computed(() => hasPublishedPolicy(chosenPublicationName.value));
  const restoreRecordingSettings = (value: Awaited<ReturnType<typeof commands.trainingStatus>>) => {
    const source = value?.metadata.deepmimic;
    if (
      !recordingSource.value ||
      !source ||
      source.trainingMethod === selectedTask.value?.baseline?.recipe
    )
      return;
    clipId.value = savedReferenceId(source);
    const settings = recordedParameters(source);
    parameters.value.num_envs = settings.num_envs;
    if (initializationMode.value !== "fresh") {
      restoredIterations = settings.iterations;
      parameters.value.iterations = restoredIterations;
    }
    parameters.value.seed = settings.seed;
  };
  const restore = (value: Awaited<ReturnType<typeof commands.trainingStatus>>) => {
    if (!value?.metadata.deepmimic) return;
    if (initializationMode.value !== "resume" || !selectedRound.value?.progress?.metadata.deepmimic)
      restoreRecordingSettings(value);
  };
  watch(
    [() => selectedRound.value?.record.runId, initializationMode, baselineOpen, publicationOpen],
    ([, mode]) => {
      if (mode === "fresh" && restoredIterations !== undefined) {
        if (parameters.value.iterations === restoredIterations) parameters.value.iterations = "";
        restoredIterations = undefined;
      }
      if (!baselineOpen.value && !publicationOpen.value && mode === "resume")
        restoreRecordingSettings(selectedRound.value?.progress ?? null);
    },
  );
  const openBaseline = () => {
    error.value = null;
    const sourceRound = selectedRound.value;
    baselineDefaults = {
      clipId: clipId.value,
      parameters: { ...parameters.value },
    };
    Object.assign(baselineSettings, {
      ...baselineDefaults,
      parameters: { ...baselineDefaults.parameters },
    });
    histories.baseline.experimentId = sourceRound?.record.experimentId ?? "";
    histories.baseline.runId = sourceRound?.record.runId ?? "";
    baselineOpen.value = true;
  };
  watch(
    () => (baselineHistory.value ? selectedRound.value?.progress?.metadata.deepmimic : undefined),
    (source) => {
      if (!baselineHistory.value) return;
      Object.assign(
        baselineSettings,
        source
          ? {
              clipId: savedReferenceId(source),
              parameters: recordedParameters(source),
            }
          : { ...baselineDefaults, parameters: { ...baselineDefaults.parameters } },
      );
    },
  );
  const refreshClips = async () => {
    const epoch = ++clipEpoch;
    loadingClips.value = true;
    clipError.value = null;
    try {
      const [saved, raw] = await Promise.allSettled([
        commands.recordingClips(null),
        commands.recordingList(),
      ]);
      if (alive && epoch === clipEpoch) {
        if (saved.status === "fulfilled") clips.value = saved.value;
        if (raw.status === "fulfilled") recordings.value = raw.value;
        if (!clipId.value) clipId.value = clips.value[0]?.id ?? "";
        clipError.value =
          [saved, raw]
            .filter((result) => result.status === "rejected")
            .map((result) => String(result.reason))
            .join("；") || null;
      }
    } catch (reason) {
      if (alive && epoch === clipEpoch)
        clipError.value = reason instanceof Error ? reason.message : String(reason);
    } finally {
      if (alive && epoch === clipEpoch) {
        loadingClips.value = false;
        loadedClips.value = true;
      }
    }
  };
  const changeTask = (select: HTMLSelectElement) => {
    const next = selectValue(select, task.value);
    if (!taskById(next)) {
      select.value = task.value;
    } else if (next !== task.value) {
      task.value = next;
      error.value = null;
      formEpoch++;
    }
  };

  const start = async () => {
    const machine = selectedMachine.value;
    const taskInfo = selectedTask.value;
    if (busy.value || loadingRounds.value || (roundsError.value && !initializationChoice.value))
      return;
    if (!machine || !taskInfo) return;
    const asBaseline = baselineHistory.value;
    const baseline = taskInfo.baseline;
    if (
      !asBaseline &&
      initializationMode.value === "fresh" &&
      isBaseline(baseline?.recipe, newExperimentId.value)
    ) {
      showMessage(`${baseline?.recipe}- 开头的训练 ID 用于基线对照。`, { type: "error" });
      return;
    }
    if (!asBaseline && initializationMode.value === "fresh" && experimentConflict.value) {
      showMessage(experimentConflict.value, { type: "error" });
      return;
    }
    preparing.value = true;
    try {
      error.value = null;
      const parent = selectedRound.value;
      const checkpoint = parentCheckpoint.value;
      const mode = asBaseline ? "fresh" : initializationMode.value;
      if (mode !== "fresh" && (!parent || !checkpoint))
        throw new Error("所选任务没有可用的历史保存点");
      const args = ["run", "train", taskInfo.taskId];
      let provenance = "";
      if (taskInfo.source.kind === "script") {
        const key = taskInfo.source.parameterKey;
        const rule = taskParameters.value.find((parameter) => parameter.key === key);
        if (!rule?.flag) throw new Error(`任务缺少参数 ${key}`);
        const defaultPath = typeof rule.defaultValue === "string" ? rule.defaultValue : "";
        const path = sourceScript.value.trim() || defaultPath;
        if (!path) throw new Error(`请填写${taskInfo.source.label}`);
        args.push(rule.flag, path);
        provenance = `python-source:${path}`;
      }
      const fields = asBaseline ? baselineSettings.parameters : parameters.value;
      const overrides: Record<string, number> = {};
      for (const { key, kind, label, flag, minimum, maximum } of numericParameters.value) {
        if (!fields[key]) continue;
        const value = Number(fields[key]);
        if (
          !(kind === "integer" ? Number.isSafeInteger(value) : Number.isFinite(value)) ||
          (minimum != null && value < minimum) ||
          (maximum != null && value > maximum)
        )
          throw new Error(`${label}超出任务允许的${kind === "integer" ? "整数" : "数值"}范围`);
        overrides[key] = value;
        if (flag) args.push(flag, String(value));
      }
      let reference: Parameters<typeof commands.trainingStart>[0]["deepmimic"] = null;
      const clip = asBaseline ? selectedBaselineClip.value : selectedClip.value;
      if (taskInfo.source.kind === "recording") {
        if (!clip) throw new Error(`请选择${taskInfo.source.label}`);
        reference = {
          clipId: clip.kind === "clip" ? clip.id : null,
          recordingId: clip.kind === "recording" ? clip.recording_id : null,
          numEnvs: overrides.num_envs ?? null,
          iterations: overrides.iterations ?? null,
          seed: overrides.seed ?? null,
          baseline: asBaseline,
        };
      }
      sourceNoticeClosed.value = true;
      const started = await commands.trainingStart({
        initialization:
          mode !== "fresh" && parent && checkpoint
            ? {
                mode,
                parentRunId: parent.record.runId,
                checkpoint: checkpoint.id,
                resetNormalization: mode === "adapt" && resetNormalization.value,
              }
            : null,
        program: "uv",
        args: reference ? [] : args,
        virtualMachineId: machine.id,
        policyId: null,
        experimentId:
          asBaseline && baseline && clip && taskInfo.source.kind === "recording"
            ? uniqueExperimentId(
                `${baseline.recipe}-${recordingSlug(clip.recording_id, clip.name, taskInfo.source.nameSuffix)}`,
                usedExperimentIds.value,
              )
            : mode === "fresh"
              ? newExperimentId.value
              : selectedExperimentId.value,
        replaceExistingExperiment:
          !asBaseline && mode === "fresh" && canReplaceExperiment.value && replaceExperiment.value,
        recipe: asBaseline && baseline ? baseline.recipe : taskInfo.recipe,
        teacherMotionProvenance: provenance,
        datasetPath: null,
        deepmimic: reference,
      });
      if (asBaseline) {
        histories.baseline.experimentId = started.metadata.experimentId;
        histories.baseline.runId = started.runId;
      }
      if (store.state.training?.runId !== started.runId) store.applyTrainingProgress(started);
      await refreshRounds();
    } catch (reason) {
      const message = reason instanceof Error ? reason.message : String(reason);
      if (message.startsWith("训练 ID 已存在")) showMessage(message, { type: "error" });
      else error.value = message;
    } finally {
      preparing.value = false;
    }
  };

  const stop = async () => {
    if (stopping.value) return;
    stopping.value = true;
    try {
      error.value = null;
      await commands.trainingStop();
    } catch (reason) {
      error.value = reason instanceof Error ? reason.message : String(reason);
    } finally {
      stopping.value = false;
    }
  };

  const openResult = async (runId: string) => {
    try {
      await commands.trainingOpenResult(runId);
    } catch (reason) {
      error.value = reason instanceof Error ? reason.message : String(reason);
    }
  };

  const refreshRounds = async (background = false) => {
    const epoch = ++roundsEpoch;
    if (!background) loadingRounds.value = true;
    roundsError.value = null;
    try {
      const result = await commands.trainingRounds();
      if (alive && epoch === roundsEpoch) rounds.value = result;
    } catch (reason) {
      if (alive && epoch === roundsEpoch)
        roundsError.value = reason instanceof Error ? reason.message : String(reason);
    } finally {
      if (alive && epoch === roundsEpoch) {
        loadingRounds.value = false;
        loadedRounds.value = true;
      }
    }
  };
  const refreshPublicationTargets = async () => {
    const epoch = ++publicationTargetsEpoch;
    loadingPublicationTargets.value = true;
    try {
      const result = await commands.trainingPublicationTargets();
      if (alive && epoch === publicationTargetsEpoch) publicationTargets.value = result;
    } catch (reason) {
      if (alive && epoch === publicationTargetsEpoch && publicationOpen.value)
        error.value = reason instanceof Error ? reason.message : String(reason);
    } finally {
      if (alive && epoch === publicationTargetsEpoch) loadingPublicationTargets.value = false;
    }
  };
  const openPublication = () => {
    const round = selectedRound.value;
    const fallback =
      rounds.value.find((item) => item.record.taskId === task.value && item.checkpoints.length) ??
      rounds.value.find((item) => item.checkpoints.length);
    const target = round?.checkpoints.length ? round : fallback;
    error.value = null;
    publicationName.value = null;
    publicationTargetId.value = "";
    publicationMessage.value = "";
    publicationTaskId.value = target?.record.taskId ?? "";
    histories.publication.experimentId = target?.record.experimentId ?? "";
    histories.publication.runId = target?.record.runId ?? "";
    publicationOpen.value = true;
  };
  watch(publicationTasks, (availableTasks) => {
    if (publicationOpen.value && !availableTasks.includes(publicationTaskId.value)) {
      publicationTaskId.value = availableTasks.includes(task.value)
        ? task.value
        : (availableTasks[0] ?? "");
    }
  });
  watch(
    () => publicationOpen.value && canPublish.value,
    (available) => {
      if (available && !publicationTargets.value.length) void refreshPublicationTargets();
    },
  );
  const roundPolling = useIntervalFn(() => void refreshRounds(true), 5000, { immediate: false });
  watch(running, (active) => {
    if (active) {
      void refreshRounds(true);
      roundPolling.resume();
    } else {
      roundPolling.pause();
    }
  });
  const clearCandidatePreview = () => {
    previewEpoch++;
    playback.pause();
    playbackStarted = undefined;
    candidateIndex.value = 0;
    candidatePreview.value = undefined;
    previewing.value = false;
  };
  const checkpointRequest = () => {
    const runId = selectedRound.value?.record.runId;
    const checkpointId = previewCheckpoint.value?.id;
    const virtualMachineId = previewMachine.value?.id;
    if (!runId || !checkpointId || !virtualMachineId) return null;
    return { runId, checkpointId, virtualMachineId };
  };
  const previewCandidate = async () => {
    const request = checkpointRequest();
    if (!request || !canPreview.value || previewing.value) return;
    checkpointChoice.value = request.checkpointId;
    clearCandidatePreview();
    const epoch = previewEpoch;
    previewing.value = true;
    error.value = null;
    try {
      const preview = await commands.trainingPreview({
        ...request,
        ...(previewStart.value ? { startId: previewStart.value.id } : {}),
      });
      if (alive && epoch === previewEpoch) {
        candidatePreview.value = preview;
      }
    } catch (reason) {
      if (alive && epoch === previewEpoch)
        error.value = reason instanceof Error ? reason.message : String(reason);
    } finally {
      if (alive && epoch === previewEpoch) previewing.value = false;
    }
  };
  const addTemporary = async () => {
    const request = checkpointRequest();
    if (!request || addingTemporary.value) return;
    addingTemporary.value = true;
    error.value = null;
    try {
      const policy = await commands.trainingAddTemporaryOnnx(request);
      store.state.policies = await commands.policyList();
      store.state.selectedVirtualMachine = request.virtualMachineId;
      store.state.selectedPolicyId = policy.id;
      store.state.previewInput = inputForPolicy(policy);
      showMessage("已临时添加到 ONNX，本次启动有效。", { type: "success" });
    } catch (reason) {
      if (alive) error.value = reason instanceof Error ? reason.message : String(reason);
    } finally {
      addingTemporary.value = false;
    }
  };
  watch([publicationOpen, baselineOpen, () => selectedRound.value?.record.runId], () => {
    checkpointChoice.value = "";
    startChoice.value = "";
    previewMachineId.value = "";
    clearCandidatePreview();
  });
  const publish = async () => {
    const parent = selectedRound.value;
    const checkpoint = previewCheckpoint.value;
    const name = chosenPublicationName.value;
    const appendTo = publicationTargetId.value || null;
    if (publishing.value || !canPublish.value || !parent || !checkpoint || !name) return;
    publishing.value = true;
    error.value = null;
    publicationMessage.value = "";
    try {
      store.state.policies = await commands.policyList();
      if (hasPublishedPolicy(name)) return;
      const policy = await commands.trainingPublish(
        parent.record.runId,
        checkpoint.id,
        name,
        appendTo,
      );
      store.state.policies = await commands.policyList();
      publicationMessage.value = `已发布：${policy.name}`;
      void refreshPublicationTargets();
    } catch (reason) {
      error.value = reason instanceof Error ? reason.message : String(reason);
    } finally {
      publishing.value = false;
    }
  };
  watch(
    () => selectedRound.value?.record.runId,
    () => {
      if (!publicationOpen.value) return;
      publicationName.value = null;
      publicationMessage.value = "";
      error.value = null;
    },
  );
  watch(
    () => progress.value?.phase,
    (phase) => {
      if (phase && phase !== "starting" && phase !== "running") void refreshRounds();
    },
  );

  onMounted(() => {
    void refreshRounds();
    restore(progress.value);
    void refreshClips();
    const epoch = formEpoch;
    void commands
      .trainingStatus()
      .then((value) => {
        if (!alive) return;
        if (!store.state.training) {
          store.applyTrainingProgress(value);
          if (epoch === formEpoch) restore(value);
        }
      })
      .catch(() => undefined)
      .finally(() => {
        if (alive) loadingStatus.value = false;
      });
  });
  const renderPreviewSource = () =>
    publicationWorkflow.value || selectedRound.value?.checkpoints.length ? (
      <section class={style.form} aria-label="模型预览设置">
        {selectedRound.value?.previewError && (
          <p role="alert">{selectedRound.value.previewError}</p>
        )}
        {publicationWorkflow.value &&
          !previewStarts.value.length &&
          !selectedRound.value?.previewError && <p>该轮没有可用的预览初态。</p>}
        {previewMachines.value.length > 0 && (
          <label>
            <span>预览模拟机</span>
            <Select
              value={previewMachine.value?.id ?? ""}
              onSelectionChange={(select) => {
                previewMachineId.value = select.value;
                clearCandidatePreview();
              }}
            >
              {previewMachines.value.map((machine) => (
                <option value={machine.id} key={machine.id}>
                  {machine.name}
                </option>
              ))}
            </Select>
          </label>
        )}
        {!previewMachine.value && !selectedRound.value?.previewError && (
          <p>
            {previewModelKind.value
              ? `请先创建 ${previewModelKind.value.toUpperCase()} 模拟机。`
              : "没有与当前训练模型匹配的模拟机。"}
          </p>
        )}
        {!!selectedRound.value?.checkpoints.length && (
          <label>
            <span>预览保存点</span>
            <Select
              value={previewCheckpoint.value?.id ?? ""}
              onSelectionChange={(select) => {
                checkpointChoice.value = select.value;
                clearCandidatePreview();
              }}
            >
              {selectedRound.value.checkpoints.map((checkpoint) => (
                <option key={checkpoint.id} value={checkpoint.id}>
                  第 {checkpoint.iteration} 次更新
                </option>
              ))}
            </Select>
          </label>
        )}
        {!!previewStarts.value.length && (
          <label>
            <span>起始姿势</span>
            <Select
              value={previewStart.value?.id ?? ""}
              onSelectionChange={(select) => {
                startChoice.value = select.value;
                clearCandidatePreview();
              }}
            >
              {previewStarts.value.map((pose) => (
                <option key={pose.id} value={pose.id}>
                  {pose.label}
                </option>
              ))}
            </Select>
          </label>
        )}
      </section>
    ) : null;
  const renderHistoryFields = (disabled: boolean) => (
    <>
      {(experimentIds.value.length > 0 || baselineHistory.value) && (
        <label>
          <span>训练历史</span>
          <Select
            value={selectedExperimentId.value}
            disabled={disabled || loadingRounds.value}
            onSelectionChange={(select) => {
              const next = baselineHistory.value
                ? select.value
                : selectValue(select, selectedExperimentId.value);
              if (next === selectedExperimentId.value) return;
              currentHistory.value.experimentId = next;
              currentHistory.value.runId = "";
              formEpoch++;
            }}
          >
            {baselineHistory.value && <option value="">新建基线</option>}
            {experimentIds.value.map((id) => (
              <option key={id} value={id}>
                {id}
              </option>
            ))}
          </Select>
        </label>
      )}
      <label>
        <span>历史轮次（继承或发布）</span>
        <Select
          value={selectedRound.value?.record.runId ?? ""}
          disabled={disabled || !historyRounds.value.length}
          onSelectionChange={(select) => {
            const previous = selectedRound.value?.record.runId ?? "";
            const next = selectValue(select, previous);
            if (next === previous) return;
            currentHistory.value.runId = next;
            formEpoch++;
          }}
        >
          {!historyRounds.value.length && (
            <option value="">
              {loadingRounds.value
                ? "正在读取训练历史…"
                : roundsError.value
                  ? "读取训练历史失败"
                  : publicationOpen.value
                    ? "暂无可用的训练保存点"
                    : baselineHistory.value
                      ? "未选择历史轮次"
                      : "当前模拟机没有匹配的历史轮次"}
            </option>
          )}
          {historyRounds.value.map((round) => (
            <option key={round.record.runId} value={round.record.runId}>
              第 {round.record.round} 轮 ·{" "}
              {baselineHistory.value &&
                (isBaseline(
                  selectedTask.value?.baseline?.recipe,
                  round.record.experimentId,
                  round.progress?.metadata.deepmimic?.trainingMethod,
                )
                  ? `${selectedTask.value?.baseline?.label} · `
                  : "普通训练 · ")}
              {(progress.value?.runId === round.record.runId
                ? progress.value.phase
                : round.progress?.phase) ?? (round.checkpoints.length ? "已有保存点" : "未启动")}
            </option>
          ))}
        </Select>
      </label>
    </>
  );

  const renderRunData = (value: NonNullable<typeof progress.value>) => (
    <>
      <div class={style.metrics}>
        <span>
          step {value.step ?? "—"}
          {value.totalSteps != null && ` / ${value.totalSteps}`}
        </span>
        <span>reward {value.reward?.toFixed(4) ?? "—"}</span>
        <span>loss {value.loss?.toFixed(4) ?? "—"}</span>
      </div>
      <div class={style.metadata}>
        <span>run {value.runId}</span>
        <span>
          {value.metadata.bodyTemplateId} v{value.metadata.bodyVersion} ·{" "}
          {value.metadata.servoProfile}
        </span>
        <span>
          {value.metadata.policyLayout.obsLen}/{value.metadata.policyLayout.actionLen} ·{" "}
          {value.metadata.policyLayout.controlHz} Hz
        </span>
        <span>{value.metadata.recipe}</span>
      </div>
    </>
  );

  const renderIteration = (source: TrainingProvenance, round?: number) => (
    <div class={style.metadata} key={round}>
      {round !== undefined && <span>第 {round} 轮</span>}
      <span>
        {(publicationOpen.value ? publicationTask.value : selectedTask.value)?.source.label ??
          "录制来源"}
        ：{referenceName(savedReferenceId(source))}
      </span>
      <span>seed {source.seed}</span>
      <span>
        {source.numEnvs} 环境 × {source.iterations} 次迭代
      </span>
    </div>
  );

  const renderProgress = (value: NonNullable<typeof progress.value>) => (
    <div class={style.progressCard}>
      <div class={style.progressHeader}>
        <strong>{value.message || "等待训练输出…"}</strong>
        {value.percent != null && <span>{value.percent.toFixed(1)}%</span>}
      </div>
      {renderRunData(value)}
      {value.metadata.deepmimic && renderIteration(value.metadata.deepmimic)}
      <small class={style.resultDir}>结果目录：{value.resultDir}</small>
      <button type="button" onClick={() => void openResult(value.runId)}>
        打开结果目录
      </button>
      {value.line && <pre class={style.runOutput}>{value.line}</pre>}
    </div>
  );

  const renderPublicationPage = () => {
    const round = selectedRound.value;
    const value = progress.value?.runId === round?.record.runId ? progress.value : round?.progress;
    return (
      <div class={style.content}>
        <header class={style.header}>
          <div class={style.publicationActions}>
            <button
              type="button"
              disabled={previewing.value || !canPreview.value}
              onClick={() => void previewCandidate()}
            >
              {previewing.value ? "预览中…" : "预览"}
            </button>
            <button
              type="button"
              disabled={addingTemporary.value || !previewCheckpoint.value || !previewMachine.value}
              onClick={() => void addTemporary()}
            >
              {addingTemporary.value ? "添加中…" : "临时添加到 ONNX"}
            </button>
            <button
              type="button"
              disabled={publishing.value || !canPublish.value || publicationNameExists.value}
              onClick={() => void publish()}
            >
              {publishing.value ? "发布中…" : "发布"}
            </button>
          </div>
          <div class={style.publicationActions}>
            <button
              type="button"
              disabled={!round}
              onClick={() => round && void openResult(round.record.runId)}
            >
              打开记录
            </button>
            <button
              type="button"
              disabled={loadingRounds.value}
              onClick={() => void refreshRounds()}
            >
              刷新训练结果
            </button>
            <button
              type="button"
              disabled={publishing.value}
              onClick={() => {
                publicationOpen.value = false;
                error.value = null;
              }}
            >
              返回训练
            </button>
          </div>
        </header>
        <div class={style.form}>
          {publicationTasks.value.length > 0 && (
            <label>
              <span>训练任务</span>
              <Select
                value={publicationTaskId.value}
                onSelectionChange={(select) => {
                  publicationTaskId.value = selectValue(select, publicationTaskId.value);
                  histories.publication.experimentId = "";
                  histories.publication.runId = "";
                }}
              >
                {publicationTasks.value.map((id) => (
                  <option value={id} key={id}>
                    {taskById(id)?.label ?? id}
                  </option>
                ))}
              </Select>
            </label>
          )}
          {renderHistoryFields(publishing.value)}
          {renderPreviewSource()}
          {!publicationWorkflow.value && !!round && (
            <>
              <label>
                <span>追加到</span>
                <Select
                  value={publicationTargetId.value}
                  disabled={publishing.value || loadingPublicationTargets.value}
                  onSelectionChange={(select) => (publicationTargetId.value = select.value)}
                >
                  <option value="">新建发布</option>
                  {compatiblePublicationTargets.value.map((target) => (
                    <option key={target.id} value={target.id}>
                      {target.name}
                    </option>
                  ))}
                </Select>
              </label>
              <label>
                <span>策略名称</span>
                <input
                  value={publicationName.value ?? defaultPublicationName.value}
                  placeholder={defaultPublicationName.value}
                  disabled={publishing.value}
                  onInput={(event) => (publicationName.value = inputValue(event))}
                />
              </label>
            </>
          )}
        </div>
        {roundsError.value && <p role="alert">{roundsError.value}</p>}
        {publicationWorkflow.value && (
          <p class={style.metadata}>预览使用录制初态，临时 ONNX 从当前模拟状态接管。</p>
        )}
        {canPublish.value && publicationNameExists.value && (
          <p class={style.error}>已有同名策略，请修改策略名称。</p>
        )}
        {previewSummary.value && (
          <p role="status" class={style.metadata}>
            {previewSummary.value}
          </p>
        )}
        {value && renderRunData(value)}
        {round &&
          historyRounds.value.toReversed().map(({ record, progress: roundProgress }) => {
            const source = roundProgress?.metadata.deepmimic;
            return record.round <= round.record.round && source
              ? renderIteration(source, record.round)
              : null;
          })}
        {value?.line && <pre class={style.runOutput}>{value.line}</pre>}
        {publicationMessage.value && <p role="status">{publicationMessage.value}</p>}
        {error.value && <p class={style.error}>{error.value}</p>}
      </div>
    );
  };

  const renderParameters = (fields: typeof parameters.value) => (
    <div class={style.parameters}>
      {numericParameters.value.map((rule) => (
        <label key={rule.key}>
          <span>{rule.label}</span>
          <input
            type="number"
            min={rule.minimum ?? undefined}
            max={rule.maximum ?? undefined}
            step={rule.kind === "number" ? "any" : "1"}
            placeholder={String(rule.defaultValue ?? "任务默认")}
            value={fields[rule.key] ?? ""}
            disabled={busy.value}
            onInput={(event) => {
              fields[rule.key] = inputValue(event);
              if (fields === parameters.value && rule.key === "iterations")
                restoredIterations = undefined;
            }}
          />
        </label>
      ))}
    </div>
  );

  const renderTrainButton = (disabled: boolean) => (
    <div class={style.actions}>
      <button
        type="button"
        disabled={stopping.value || (!running.value && (busy.value || disabled))}
        onClick={() => void (running.value ? stop() : start())}
      >
        {stopping.value ? "停止中…" : running.value ? "停止" : "开始训练"}
      </button>
    </div>
  );

  const renderCurrentProgress = (asBaseline: boolean) => {
    const current = progress.value;
    if (!current || current.phase === "finished") return null;
    const baseline = tasks.value.some((item) =>
      isBaseline(
        item.baseline?.recipe,
        current.metadata.experimentId,
        current.metadata.deepmimic?.trainingMethod,
      ),
    );
    return baseline === asBaseline ? renderProgress(current) : null;
  };

  const renderClipOptions = (id: string, available: boolean) => (
    <>
      <option value="">请选择录制或片段</option>
      {id && !available && (
        <option value={id} disabled>
          {id}（来源不可用）
        </option>
      )}
      {[
        ["clip", "已截取片段"],
        ["recording", "完整录制"],
      ].map(([kind, label]) => {
        const items = availableReferences.value.filter((item) => item.kind === kind);
        return (
          !!items.length && (
            <optgroup key={kind} label={label}>
              {items.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.label}
                </option>
              ))}
            </optgroup>
          )
        );
      })}
    </>
  );

  const renderRecordingSource = (id: string, available: boolean, select: (id: string) => void) => (
    <div>
      <div class={style.rewardSource}>
        <label>
          <span>{recordingSource.value?.label}</span>
          <Select
            value={id}
            disabled={busy.value || loadingClips.value}
            onSelectionChange={(element) => select(selectValue(element, id))}
          >
            {renderClipOptions(id, available)}
          </Select>
        </label>
        <button
          class={style.refreshSource}
          type="button"
          title={`刷新${recordingSource.value?.label ?? "录制来源"}`}
          disabled={loadingClips.value || busy.value}
          onClick={() => void refreshClips()}
        >
          刷新
        </button>
      </div>
      {clipError.value && <p class={style.error}>{clipError.value}</p>}
    </div>
  );

  const renderBaselinePage = () => (
    <div class={style.content}>
      <header class={style.header}>
        <h2>基线对照</h2>
        <div class={style.publicationActions}>
          <button type="button" onClick={openPublication}>
            策略发布
          </button>
          <button
            type="button"
            onClick={() => {
              baselineOpen.value = false;
              error.value = null;
            }}
          >
            返回训练
          </button>
        </div>
      </header>
      <div class={style.form}>
        {renderHistoryFields(preparing.value)}
        {renderRecordingSource(
          baselineSettings.clipId,
          Boolean(selectedBaselineClip.value),
          (id) => {
            baselineSettings.clipId = id;
            formEpoch++;
          },
        )}
        <Checkbox label={selectedTask.value?.baseline?.label ?? "基线"} stacked checked disabled />
        {renderParameters(baselineSettings.parameters)}
        {renderTrainButton(
          loadingRounds.value || !selectedMachine.value || !selectedBaselineClip.value,
        )}
      </div>
      {error.value && <p class={style.error}>{error.value}</p>}
      {renderCurrentProgress(true)}
    </div>
  );

  const renderTrainingForm = () => (
    <>
      {renderHistoryFields(preparing.value)}
      {scriptSource.value && (
        <label>
          <span>{scriptSource.value.label}</span>
          <input
            value={sourceScript.value}
            disabled={busy.value}
            placeholder={scriptSource.value.placeholder}
            onInput={(event) => (sourceScript.value = inputValue(event))}
          />
        </label>
      )}
      <label>
        <span>训练规则</span>
        <Select
          value={initializationMode.value}
          disabled={busy.value}
          onSelectionChange={(select) => {
            const value = selectValue(select, initializationMode.value);
            if (value === "fresh" || value === "resume" || value === "adapt") {
              initializationChoice.value = value;
              formEpoch++;
            }
          }}
        >
          <option value="fresh">从头训练</option>
          <option value="resume" disabled={!parentCheckpoint.value}>
            继续训练（恢复完整训练状态）
          </option>
          <option value="adapt" disabled={!parentCheckpoint.value}>
            适配（继承 actor，重置 critic 和优化器）
          </option>
        </Select>
      </label>
      {recordingSource.value &&
        renderRecordingSource(clipId.value, Boolean(selectedClip.value), (id) => {
          clipId.value = id;
          formEpoch++;
        })}
      {initializationMode.value === "adapt" && (
        <Checkbox
          label="重置观测归一化统计"
          stacked
          checked={resetNormalization.value}
          disabled={busy.value}
          onChange={(checked) => (resetNormalization.value = checked)}
        />
      )}
      {roundsError.value && <p role="alert">读取训练历史失败：{roundsError.value}</p>}
      {renderParameters(parameters.value)}
      {initializationMode.value === "fresh" && (
        <div class={style.experimentName}>
          <label>
            <span>训练 ID</span>
            <input
              value={enteredExperimentId.value ?? defaultExperimentId.value}
              placeholder={defaultExperimentId.value}
              disabled={busy.value || loadingRounds.value}
              onInput={(event) => {
                enteredExperimentId.value = inputValue(event);
                formEpoch++;
              }}
            />
          </label>
          <Checkbox
            class={style.replaceExperiment}
            label="删除同名训练"
            stacked
            checked={replaceExperiment.value}
            disabled={busy.value || loadingRounds.value}
            onChange={(checked) => (replaceExperiment.value = checked)}
          />
        </div>
      )}
      {renderTrainButton(
        loadingRounds.value ||
          (!!roundsError.value && !initializationChoice.value) ||
          (initializationMode.value !== "fresh" && !parentCheckpoint.value) ||
          !selectedMachine.value ||
          (!!recordingSource.value && !selectedClip.value),
      )}
    </>
  );

  const renderTrainingPage = () => (
    <div class={style.content}>
      <header class={style.header}>
        <h2>{selectedMachine.value?.name ?? "未选择模拟机"}</h2>
        <div class={style.publicationActions}>
          {selectedTask.value?.baseline && (
            <button
              type="button"
              disabled={
                loadingTraining.value ||
                !!taskLoadError.value ||
                loadingClips.value ||
                loadingRounds.value
              }
              onClick={openBaseline}
            >
              基线对照
            </button>
          )}
          <button type="button" disabled={!loadedRounds.value} onClick={openPublication}>
            策略发布
          </button>
        </div>
      </header>

      <div class={style.form}>
        <label>
          <span>任务</span>
          <Select
            value={task.value}
            disabled={busy.value || !tasks.value.length}
            onSelectionChange={changeTask}
          >
            {!tasks.value.length && (
              <option value="">{taskListError.value ? "无可用任务" : "正在读取任务…"}</option>
            )}
            {tasks.value.map(({ taskId, label }) => (
              <option key={taskId} value={taskId}>
                {label}
              </option>
            ))}
          </Select>
        </label>
        {!busy.value &&
          !loadingTraining.value &&
          !taskLoadError.value &&
          taskSourceWarning.value && <p class={style.metadata}>{taskSourceWarning.value}</p>}
        {loadingTraining.value ? (
          <p class={style.pageStatus} role="status">
            <span class={style.spinner} aria-hidden="true" />
            正在加载训练…
          </p>
        ) : taskLoadError.value ? (
          <p class={style.pageStatus} role="alert">
            {taskLoadError.value}
          </p>
        ) : (
          renderTrainingForm()
        )}
      </div>

      {!loadingTraining.value && !taskLoadError.value && (
        <>
          {error.value && <p class={style.error}>{error.value}</p>}
          {renderCurrentProgress(false)}
        </>
      )}
    </div>
  );

  return () => (
    <>
      <SceneStage
        training={
          publicationOpen.value ? (candidateFrame.value ?? null) : store.state.trainingFrame
        }
        onMeshesReady={(scene) => {
          const preview = candidatePreview.value;
          if (
            publicationOpen.value &&
            preview &&
            preview.scene === toRaw(scene) &&
            preview.frames.length > 1
          )
            playback.resume();
        }}
      />
      <section
        class={style.trainingPage}
        aria-label={
          publicationOpen.value ? "策略发布" : baselineOpen.value ? "基线对照" : "本地训练"
        }
      >
        <ScrollArea
          fill
          key={publicationOpen.value ? "publication" : baselineOpen.value ? "baseline" : "training"}
        >
          {publicationOpen.value
            ? renderPublicationPage()
            : baselineOpen.value
              ? renderBaselinePage()
              : renderTrainingPage()}
        </ScrollArea>
      </section>
    </>
  );
});
