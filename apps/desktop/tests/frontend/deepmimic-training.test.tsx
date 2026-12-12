import { flushPromises, type VueWrapper } from "@vue/test-utils";
import { afterEach, describe, expect, it, vi } from "vitest";
import * as commands from "../../generated/types";
import { TestBackend } from "../bridge/test-backend";
import { MemoryBackend } from "../bridge/memory";
import { memoryServoCatalog } from "../fixtures/servoCatalog.fixture";
import { buttonByText, mountApp, setupAppTests } from "./app-harness";

const bundle = {
  id: "bundle-a",
  name: "Velstand reference",
  recording_id: "velstand-1795452546188-10300-1795452570447-0",
  body_id: "official",
  frames: 352,
  duration_s: 7.02,
  control_s: 0.02,
  model_kind: "xl330",
} satisfies Awaited<ReturnType<typeof commands.recordingClips>>[number];

const rawRecording = {
  id: "raw-recording",
  name: "Raw recording",
  appSessionId: "session",
  duckId: "duck",
  path: "",
  startedAtMs: 1,
  endedAtMs: 2,
  state: "complete",
  frames: 12,
  droppedFrames: 0,
  error: null,
} satisfies Awaited<ReturnType<typeof commands.recordingList>>[number];

const taskArgs = ["run", "train", "Microduck-DeepMimic-Velstand-Flat-v1"];

function field(wrapper: VueWrapper, label: string) {
  const row = wrapper.findAll("label").find((candidate) => candidate.find("span").text() === label);
  if (!row) throw new Error(`missing field ${label}`);
  return row.get("input,select");
}

async function open() {
  const app = await mountApp(new TestBackend(memoryServoCatalog));
  const machine = app.store.state.virtualMachines[0];
  app.store.state.virtualMachines.push({
    ...machine,
    id: "official-xl330",
    modelKind: "xl330",
    servoModel: "xl330",
    name: "XL330",
  });
  app.store.state.selectedVirtualMachine = "official-xl330";
  await buttonByText(app.wrapper, "训练").trigger("click");
  await flushPromises();
  return app;
}

async function progress() {
  return new MemoryBackend(memoryServoCatalog).trainingStart({
    program: "uv",
    args: [],
    virtualMachineId: "official-xl330",
    policyId: null,
    experimentId: null,
    recipe: "deepmimic",
    teacherMotionProvenance: "bundle-a",
  });
}

describe("DeepMimic training requests", () => {
  setupAppTests();
  afterEach(() => vi.restoreAllMocks());

  it("uses the current XL330 and sends one structured request with the first experiment defaults", async () => {
    vi.spyOn(commands, "recordingClips").mockResolvedValue([
      bundle,
      { ...bundle, id: "other", body_id: "other" },
    ]);
    vi.spyOn(commands, "recordingList").mockResolvedValue([rawRecording]);
    vi.spyOn(commands, "trainingStatus").mockResolvedValue(null);
    const { wrapper, host, store } = await open();
    store.state.teacherDatasetPath = "previous-bc-dataset";
    await field(wrapper, "任务").setValue("Microduck-DeepMimic-Velstand-Flat-v1");
    await flushPromises();
    expect(wrapper.get('[aria-label="本地训练"] h2').text()).toBe("XL330");
    expect(field(wrapper, "并行环境数").attributes("placeholder")).toBe("6912");
    expect(field(wrapper, "迭代数").attributes("placeholder")).toBe("30");
    expect(field(wrapper, "随机种子").attributes("placeholder")).toBe("42");
    const seed = field(wrapper, "随机种子");
    const details = wrapper.get('[aria-label="域随机化参数"]');
    const randomization = details.get('p[aria-live="polite"]');
    expect(randomization.text()).toContain("随机化的基础种子");
    const enabledClass = randomization.attributes("class");
    await seed.setValue("0");
    expect(randomization.text()).toBe("关闭随机化");
    expect(randomization.attributes("class")).not.toBe(enabledClass);
    await seed.setValue("");
    expect(randomization.text()).toContain("随机化的基础种子");
    expect(details.text()).toContain("BAM 供电电压");
    expect(details.text()).toContain("6.5–8.2 V");
    expect(buttonByText(wrapper, "开始训练").element.compareDocumentPosition(details.element)).toBe(
      Node.DOCUMENT_POSITION_FOLLOWING,
    );
    const rule = field(wrapper, "训练规则").element;
    expect(field(wrapper, "训练 ID").element.compareDocumentPosition(rule)).toBe(
      Node.DOCUMENT_POSITION_FOLLOWING,
    );
    expect(rule.compareDocumentPosition(buttonByText(wrapper, "开始训练").element)).toBe(
      Node.DOCUMENT_POSITION_FOLLOWING,
    );
    const source = field(wrapper, "奖励来源");
    expect(source.findAll("option")).toHaveLength(4);
    expect(source.get('optgroup[label="已截取片段"]').text()).toContain(bundle.name);
    await source.setValue("recording:raw-recording");
    const experimentId = wrapper.get<HTMLInputElement>(
      'input[placeholder^="deepmimic-raw-recording-"]',
    ).element.value;
    expect(experimentId).toMatch(/^deepmimic-raw-recording-[a-f0-9]{7}$/);
    await buttonByText(wrapper, "刷新").trigger("click");
    await flushPromises();
    expect(field(wrapper, "训练 ID").element).toHaveProperty("value", experimentId);
    let reject!: (reason: Error) => void;
    const start = vi.spyOn(commands, "trainingStart").mockReturnValue(
      new Promise((_, fail) => {
        reject = fail;
      }),
    );
    await buttonByText(wrapper, "开始训练").trigger("click");
    await buttonByText(wrapper, "开始训练").trigger("click");
    expect(start).toHaveBeenCalledOnce();
    expect(start).toHaveBeenCalledWith(
      expect.objectContaining({
        args: [...taskArgs, "--deepmimic-recording", rawRecording.id],
        datasetPath: null,
        policyId: null,
        virtualMachineId: "official-xl330",
        experimentId,
      }),
    );
    reject(new Error("reference history unavailable"));
    await flushPromises();
    expect(wrapper.text()).toContain("reference history unavailable");
    expect(buttonByText(wrapper, "开始训练").attributes("disabled")).toBeUndefined();
    wrapper.unmount();
    host.remove();
  });

  it("saves a clip in Logs and uses it as a training reward source", async () => {
    const trimmed = {
      ...bundle,
      id: "new-trim",
      name: "Raw recording 片段",
      recording_id: rawRecording.id,
    };
    vi.spyOn(commands, "recordingList").mockResolvedValue([rawRecording]);
    const list = vi.spyOn(commands, "recordingClips").mockResolvedValue([]);
    vi.spyOn(commands, "trainingStatus").mockResolvedValue(null);
    vi.spyOn(commands, "recordingClipIntervals").mockResolvedValue({
      recording_id: rawRecording.id,
      mcap_sha256: "a".repeat(64),
      frames_read: 12,
      read_failure: null,
      excluded_reasons: {},
      intervals: [
        {
          id: "fixture-interval",
          body_id: "official",
          model_kind: "xl330",
          control_s: 0.02,
          segment_id: 0,
          execution_generation: 1,
          first_frame: 0,
          last_frame: 11,
          first_simulation_s: 0,
          last_simulation_s: 0.22,
          frames: 12,
          excluded_reasons: {},
        },
      ],
    });
    vi.spyOn(commands, "recordingClipPreview").mockImplementation(async () => ({
      scene: await commands.officialSceneModel(),
      frames: [],
    }));
    const save = vi.spyOn(commands, "recordingClipSave").mockImplementation(async () => {
      list.mockResolvedValue([trimmed]);
      return trimmed;
    });
    const { wrapper, host } = await open();
    expect(field(wrapper, "奖励来源").text()).not.toContain("截取动作片段");
    expect(wrapper.find('[aria-label="截取动作片段"]').exists()).toBe(false);

    const settings = wrapper.get('button[aria-label="设置"]');
    await settings.trigger("click");
    await wrapper.get('button[aria-label="日志"]').trigger("click");
    await flushPromises();
    await buttonByText(wrapper, "截取动作片段").trigger("click");
    await flushPromises();
    const editor = wrapper.get('[aria-label="截取动作片段"]');
    await editor.get("form").trigger("submit");
    await flushPromises();
    expect(save).toHaveBeenCalledWith(
      expect.objectContaining({
        recording_id: rawRecording.id,
        interval_id: "fixture-interval",
        start_s: 0,
        end_s: 0.22,
      }),
    );
    expect(editor.text()).toContain(trimmed.name);

    await settings.trigger("click");
    await buttonByText(wrapper, "训练").trigger("click");
    await flushPromises();
    const source = field(wrapper, "奖励来源");
    expect(source.get('optgroup[label="已截取片段"]').text()).toContain(trimmed.name);
    await source.setValue(trimmed.id);
    const start = vi.spyOn(commands, "trainingStart").mockRejectedValue(new Error("test stop"));
    await buttonByText(wrapper, "开始训练").trigger("click");
    expect(start).toHaveBeenCalledWith(
      expect.objectContaining({ args: [...taskArgs, "--deepmimic-clip-id", trimmed.id] }),
    );
    await flushPromises();
    wrapper.unmount();
    host.remove();
  });

  it("shows Python parameter errors and permits another target without a source index", async () => {
    const list = vi
      .spyOn(commands, "recordingClips")
      .mockRejectedValue(new Error("cannot read bundles"));
    vi.spyOn(commands, "trainingStatus").mockResolvedValue(null);
    const start = vi
      .spyOn(commands, "trainingStart")
      .mockRejectedValueOnce(new Error("iterations must be positive"))
      .mockRejectedValue(new Error("test stop"));
    const { wrapper, host, store } = await open();
    await field(wrapper, "任务").setValue("Microduck-DeepMimic-Velstand-Flat-v1");
    await flushPromises();
    expect(wrapper.text()).toContain("cannot read bundles");
    expect(buttonByText(wrapper, "开始训练").attributes("disabled")).toBeDefined();
    list.mockResolvedValue([bundle]);
    await buttonByText(wrapper, "刷新").trigger("click");
    await flushPromises();
    await field(wrapper, "奖励来源").setValue(bundle.id);
    await field(wrapper, "迭代数").setValue("0");
    await buttonByText(wrapper, "开始训练").trigger("click");
    expect(start).toHaveBeenCalledWith(
      expect.objectContaining({
        args: [...taskArgs, "--iterations", "0", "--deepmimic-clip-id", bundle.id],
      }),
    );
    await flushPromises();
    expect(wrapper.text()).toContain("iterations must be positive");
    const current = store.state.virtualMachines[0];
    store.state.selectedVirtualMachine = current.id;
    await flushPromises();
    expect(store.state.selectedVirtualMachine).toBe(current.id);
    expect(wrapper.get('[aria-label="本地训练"] h2').text()).toBe(current.name);
    expect(wrapper.text()).not.toContain("按目标机型转换");
    await field(wrapper, "迭代数").setValue("");
    expect(buttonByText(wrapper, "开始训练").attributes("disabled")).toBeUndefined();
    await buttonByText(wrapper, "开始训练").trigger("click");
    expect(start).toHaveBeenCalledWith(expect.objectContaining({ virtualMachineId: current.id }));
    wrapper.unmount();
    host.remove();
  });

  it("resumes the imitation history and shows its start, stop and result actions", async () => {
    const saved = { ...(await progress()), phase: "failed" as const, message: "saved failure" };
    const source = {
      trainingMethod: "deepmimic",
      bundleId: bundle.id,
      sourceRecordingId: bundle.recording_id,
      seed: 7,
      numEnvs: 4,
      iterations: 3,
      metadataFile: "training-metadata.json",
    } satisfies commands.TrainingProvenance;
    saved.metadata.deepmimic = source;
    const baselineId = "ppo-baseline-velstand-1234567";
    const normalId = "deepmimic-velstand-1234567";
    vi.spyOn(commands, "trainingRounds").mockResolvedValue([
      {
        record: {
          runId: "saved-normal",
          experimentId: normalId,
          round: 1,
          taskId: "Microduck-DeepMimic-Velstand-Flat-v1",
          initialization: null,
        },
        progress: {
          ...saved,
          phase: "finished",
          metadata: { ...saved.metadata, servoProfile: "xl330", experimentId: normalId },
        },
        checkpoints: [{ id: "model_3", file: "model_3.pt", sha256: "a".repeat(64), iteration: 3 }],
        previewModelKind: null,
        previewStarts: [],
        previewError: null,
      },
      {
        record: {
          runId: "saved-baseline",
          experimentId: baselineId,
          round: 1,
          taskId: "Microduck-DeepMimic-Velstand-Flat-v1",
          initialization: null,
        },
        progress: {
          ...saved,
          phase: "finished",
          metadata: {
            ...saved.metadata,
            servoProfile: "xl330",
            experimentId: baselineId,
            deepmimic: { ...source, trainingMethod: "ppo-baseline", seed: 12 },
          },
        },
        checkpoints: [{ id: "model_3", file: "model_3.pt", sha256: "a".repeat(64), iteration: 3 }],
        previewModelKind: null,
        previewStarts: [],
        previewError: null,
      },
    ]);
    vi.spyOn(commands, "trainingStatus").mockResolvedValue(saved);
    vi.spyOn(commands, "recordingClips").mockResolvedValue([bundle]);
    const { wrapper, host } = await open();
    expect(field(wrapper, "任务").element).toHaveProperty(
      "value",
      "Microduck-DeepMimic-Velstand-Flat-v1",
    );
    expect(field(wrapper, "随机种子").element).toHaveProperty("value", "7");
    const page = wrapper.get('section[aria-label="本地训练"]');
    const progressRegion = () => page.get('section[aria-label="训练进度"]');
    expect(progressRegion().text()).toBe("训练进度");
    expect(page.get('[role="alert"]').text()).toBe("saved failure");
    expect(page.text()).not.toContain("基线对照");
    expect(page.text()).toContain("奖励来源");
    expect(page.text()).toContain(bundle.name);
    const history = field(wrapper, "训练历史");
    expect(history.text()).not.toContain(baselineId);
    expect(history.element).toHaveProperty("value", normalId);
    const started = {
      ...(await progress()),
      runId: "resumed-normal",
      resultDir: "memory://training/resumed-normal",
    };
    const start = vi.spyOn(commands, "trainingStart").mockImplementation(async (input) => ({
      ...started,
      metadata: {
        ...started.metadata,
        experimentId: input.experimentId ?? "",
        deepmimic: source,
      },
    }));
    const stop = vi.spyOn(commands, "trainingStop").mockResolvedValue(null);
    await buttonByText(wrapper, "开始训练").trigger("click");
    await flushPromises();
    expect(start).toHaveBeenCalledWith(
      expect.objectContaining({
        recipe: "deepmimic",
        experimentId: normalId,
        initialization: expect.objectContaining({ mode: "resume", parentRunId: "saved-normal" }),
        args: [
          ...taskArgs,
          "--num-envs",
          "4",
          "--iterations",
          "3",
          "--seed",
          "7",
          "--deepmimic-clip-id",
          bundle.id,
        ],
      }),
    );
    expect(page.text()).not.toContain("开始训练");
    expect(progressRegion().text()).toContain(started.resultDir);
    const openResult = vi.spyOn(commands, "trainingOpenResult").mockResolvedValue(null);
    await buttonByText(wrapper, "打开结果目录").trigger("click");
    expect(openResult).toHaveBeenCalledWith(started.runId);
    await buttonByText(wrapper, "停止").trigger("click");
    expect(stop).toHaveBeenCalledOnce();
    wrapper.unmount();
    host.remove();
  });

  it("prefills the historical DeepMimic settings and permits a new reference while resuming", async () => {
    const saved = { ...(await progress()), phase: "finished" as const };
    const replacement = { ...bundle, id: "bundle-b", name: "Walking reference" };
    saved.metadata.servoProfile = "xl330";
    saved.metadata.deepmimic = {
      trainingMethod: "deepmimic",
      bundleId: bundle.id,
      sourceRecordingId: bundle.recording_id,
      seed: 7,
      numEnvs: 4,
      iterations: 3,
      metadataFile: "training-metadata.json",
    };
    vi.spyOn(commands, "trainingStatus").mockResolvedValue(null);
    vi.spyOn(commands, "recordingClips").mockResolvedValue([bundle, replacement]);
    vi.spyOn(commands, "trainingRounds").mockResolvedValue([
      {
        record: {
          runId: saved.runId,
          experimentId: "velstand",
          round: 1,
          taskId: "Microduck-DeepMimic-Velstand-Flat-v1",
          initialization: null,
        },
        progress: saved,
        checkpoints: [{ id: "model_3", file: "model_3.pt", sha256: "a".repeat(64), iteration: 3 }],
        previewModelKind: null,
        previewStarts: [],
        previewError: null,
      },
    ]);
    const { wrapper, host } = await open();
    await field(wrapper, "任务").setValue("Microduck-DeepMimic-Velstand-Flat-v1");
    await flushPromises();
    const mode = field(wrapper, "训练规则");
    const source = field(wrapper, "奖励来源");
    expect(mode.get('option[value="resume"]').text()).toBe("继续训练（恢复完整训练状态）");
    expect(source.element).toHaveProperty("value", bundle.id);
    expect(source.attributes("disabled")).toBeUndefined();
    const start = vi.spyOn(commands, "trainingStart").mockRejectedValue(new Error("test stop"));
    await buttonByText(wrapper, "开始训练").trigger("click");
    expect(start).toHaveBeenCalledWith(
      expect.objectContaining({
        initialization: expect.objectContaining({
          mode: "resume",
          parentRunId: saved.runId,
          checkpoint: "model_3",
        }),
        args: [
          ...taskArgs,
          "--num-envs",
          "4",
          "--iterations",
          "3",
          "--seed",
          "7",
          "--deepmimic-clip-id",
          bundle.id,
        ],
      }),
    );
    await flushPromises();
    await source.setValue(replacement.id);
    await buttonByText(wrapper, "开始训练").trigger("click");
    expect(start).toHaveBeenLastCalledWith(
      expect.objectContaining({
        initialization: expect.objectContaining({ mode: "resume", parentRunId: saved.runId }),
        args: expect.arrayContaining(["--deepmimic-clip-id", replacement.id]),
      }),
    );
    await flushPromises();
    await mode.setValue("adapt");
    expect(mode.get('option[value="adapt"]').text()).toBe(
      "适配（继承 actor，重置 critic 和优化器）",
    );
    expect(source.attributes("disabled")).toBeUndefined();
    await source.setValue(replacement.id);
    await source.setValue("");
    expect(source.element).toHaveProperty("value", replacement.id);
    await buttonByText(wrapper, "开始训练").trigger("click");
    expect(start).toHaveBeenLastCalledWith(
      expect.objectContaining({
        initialization: expect.objectContaining({ mode: "adapt", parentRunId: saved.runId }),
        args: expect.arrayContaining(["--deepmimic-clip-id", replacement.id]),
      }),
    );
    await mode.setValue("fresh");
    expect(field(wrapper, "迭代数").element).toHaveProperty("value", "");
    expect(field(wrapper, "迭代数").attributes("placeholder")).toBe("30");
    await flushPromises();
    wrapper.unmount();
    host.remove();
  });

  it("ignores an older bundle response after refreshing or disposing the page", async () => {
    let resolve!: (value: (typeof bundle)[]) => void;
    vi.spyOn(commands, "trainingStatus").mockResolvedValue(null);
    vi.spyOn(commands, "recordingClips")
      .mockReturnValueOnce(
        new Promise((done) => {
          resolve = done;
        }),
      )
      .mockResolvedValue([bundle]);
    const { wrapper, host } = await open();
    await buttonByText(wrapper, "训练").trigger("click");
    await buttonByText(wrapper, "训练").trigger("click");
    await flushPromises();
    resolve([]);
    await flushPromises();
    expect(field(wrapper, "奖励来源").text()).toContain(bundle.name);
    wrapper.unmount();
    host.remove();
    await flushPromises();
  });
});
