import { flushPromises, type VueWrapper } from "@vue/test-utils";
import { afterEach, describe, expect, it, vi } from "vitest";
import * as commands from "../../generated/types";
import { MemoryBackend } from "../bridge/memory";
import { TestBackend } from "../bridge/test-backend";
import { memoryServoCatalog } from "../fixtures/servoCatalog.fixture";
import { taskConfiguration } from "../fixtures/taskConfiguration.fixture";
import { buttonByText, mountApp, setupAppTests, viewerSetSimulationFrame } from "./app-harness";

const round = {
  record: {
    runId: "run-parent",
    experimentId: "walk",
    round: 1,
    taskId: "Microduck-DeepMimic-Velstand-Flat-v1",
    initialization: null,
  },
  progress: null,
  previewModelKind: null,
  previewStarts: [],
  previewError: null,
  checkpoints: [
    { id: "model_10", file: "logs/model_10.pt", sha256: "a".repeat(64), iteration: 10 },
  ],
} satisfies Awaited<ReturnType<typeof commands.trainingRounds>>[number];

const reward = {
  id: "velstand-bundle",
  name: "Velstand",
  recording_id: "velstand-1795452546188-10300-1795452570447-0",
  body_id: "official",
  frames: 352,
  duration_s: 7.02,
  control_s: 0.02,
  model_kind: "xl330",
} satisfies Awaited<ReturnType<typeof commands.recordingClips>>[number];

function field(wrapper: VueWrapper, text: string) {
  const label = wrapper.findAll("label").find((item) => item.find("span").text() === text);
  if (!label) throw new Error(`missing ${text}`);
  return label.get("input,select");
}

async function savedProgress() {
  const progress = await new MemoryBackend(memoryServoCatalog).trainingStart({
    program: "uv",
    args: [],
    virtualMachineId: "test-machine",
    policyId: null,
    experimentId: null,
    recipe: "RL",
    teacherMotionProvenance: "test",
  });
  progress.metadata.servoProfile = "xl330";
  progress.metadata.deepmimic = {
    trainingMethod: "deepmimic",
    bundleId: reward.id,
    sourceRecordingId: reward.recording_id,
    seed: 0,
    numEnvs: 64,
    iterations: 50,
    metadataFile: "training-metadata.json",
  };
  return progress;
}

async function openTraining() {
  vi.spyOn(commands, "recordingClips").mockResolvedValue([reward]);
  const app = await mountApp(new TestBackend(memoryServoCatalog));
  app.store.state.virtualMachines.push({
    ...app.store.state.virtualMachines[0],
    id: "test-xl330",
    name: "XL330",
    modelKind: "xl330",
    servoModel: "xl330",
  });
  app.store.state.selectedVirtualMachine = "test-xl330";
  await buttonByText(app.wrapper, "训练").trigger("click");
  await flushPromises();
  return app;
}

describe("training rounds and explicit publication", () => {
  setupAppTests();
  afterEach(() => vi.restoreAllMocks());

  it("defaults new training to 6912 environments and accepts an explicit Eureka override", async () => {
    const scriptKey = "microduck.training.eureka-source";
    localStorage.removeItem(scriptKey);
    const eureka = "Microduck-Eureka-StandUp-Flat-v1";
    const taskSources = vi.spyOn(commands, "trainingTaskSources").mockImplementation(async (id) =>
      id === eureka
        ? {
            targetModelKind: "xl330",
            recordings: [{ id: "archived-pose", modelKinds: ["hd1910"] }],
          }
        : null,
    );
    vi.spyOn(commands, "trainingTaskConfiguration").mockImplementation(async (taskId) => {
      const configuration = taskConfiguration(taskId);
      configuration.training.numEnvs = 6912;
      return configuration;
    });
    vi.spyOn(commands, "trainingRounds").mockResolvedValue([
      {
        ...round,
        record: { ...round.record, taskId: eureka, experimentId: "stand-up" },
        previewModelKind: "xl330",
      },
      {
        ...round,
        record: {
          ...round.record,
          runId: "run-compatible",
          round: 2,
          taskId: eureka,
          experimentId: "stand-up",
        },
        previewModelKind: "hd1910-compatible",
      },
    ]);
    const start = vi.spyOn(commands, "trainingStart").mockRejectedValue(new Error("test stop"));
    const { wrapper, host, store } = await openTraining();
    expect(field(wrapper, "并行环境数").attributes("placeholder")).toBe("6912");
    await field(wrapper, "任务").setValue(eureka);
    await flushPromises();
    expect(field(wrapper, "训练规则").element).toHaveProperty("value", "resume");
    const source = field(wrapper, "数据源脚本");
    expect(source.attributes("placeholder")).toBe(
      "自定义的数据源提供脚本，默认 ./training/eureka.py",
    );
    const rewardSource = field(wrapper, "奖励来源");
    expect(source.element.closest("label")?.nextElementSibling).toBe(
      rewardSource.element.closest("label"),
    );
    expect(rewardSource.element).toHaveProperty("value", "033-seated-load-transfer");
    expect(rewardSource.findAll("option").map((option) => option.text())).toEqual([
      "014 · 蹲姿起步朝向保持",
      "029 · 分阶段评分",
      "032 · 中位起身踝关节短程引导",
      "033 · 坐姿足底承重与起身衔接",
    ]);
    expect(wrapper.text()).toContain("录制机型 HD1910 与目标机型 XL330 不同");
    const history = field(wrapper, "历史轮次（继承或发布）");
    await history.setValue("run-compatible");
    expect(wrapper.text()).toContain("录制机型 HD1910 与目标机型 XL330 不同");
    expect(taskSources.mock.calls.filter(([id]) => id === eureka)).toHaveLength(1);
    await history.setValue("run-parent");
    const count = field(wrapper, "并行环境数");
    expect(wrapper.text()).not.toContain("训练实时回放");
    expect(wrapper.text()).not.toContain("环境原点坐标");
    expect(buttonByText(wrapper, "开始训练").element.nextElementSibling?.textContent).toBe(
      "默认不接入回放，进度请查看 👇",
    );
    const progressRegion = () => wrapper.get('section[aria-label="训练进度"]');
    expect(progressRegion().text()).toBe("训练进度");
    expect(count.attributes("placeholder")).toBe("6912");
    expect(field(wrapper, "迭代数").attributes("placeholder")).toBe("30");
    await buttonByText(wrapper, "开始训练").trigger("click");
    await flushPromises();
    expect(start).toHaveBeenCalledTimes(1);
    expect(start.mock.lastCall?.[0].args).not.toContain("--num-envs");
    expect(start.mock.lastCall?.[0]).toMatchObject({
      experimentId: "stand-up",
      initialization: { mode: "resume", parentRunId: "run-parent" },
    });
    expect(start.mock.lastCall?.[0].args).toEqual(["run", "train", eureka]);
    expect(wrapper.text()).not.toContain("训练时会转换输入");
    await field(wrapper, "训练规则").setValue("fresh");
    expect(field(wrapper, "训练 ID").element).toHaveProperty(
      "value",
      expect.stringMatching(/^eureka-velstand-[a-f0-9]{7}$/),
    );
    await source.setValue("D:/fixture/training/eureka.py");
    await rewardSource.setValue("029-startup-phase");
    await count.setValue("512");
    await field(wrapper, "训练 ID").setValue("eureka-switch-target");
    const machine = store.state.virtualMachines.find(
      ({ modelKind }) => modelKind === "hd1910-compatible",
    )!;
    store.state.selectedVirtualMachine = machine.id;
    await flushPromises();
    expect(field(wrapper, "训练规则").element).toHaveProperty("value", "fresh");
    expect(taskSources.mock.calls.filter(([id]) => id === eureka)).toHaveLength(1);
    await buttonByText(wrapper, "开始训练").trigger("click");
    await flushPromises();
    expect(start.mock.lastCall?.[0]).toMatchObject({
      experimentId: "eureka-switch-target",
      virtualMachineId: machine.id,
      initialization: null,
    });
    const args = start.mock.lastCall?.[0].args ?? [];
    expect(args.slice(args.indexOf("--num-envs"))).toEqual(["--num-envs", "512"]);
    expect(args).not.toContain("--live-preview");
    expect(args).not.toContain("--report-env-origins");
    expect(args).toContain("D:/fixture/training/eureka.py");
    expect(args.slice(args.indexOf("--reward"), args.indexOf("--reward") + 2)).toEqual([
      "--reward",
      "029-startup-phase",
    ]);
    expect(localStorage.getItem(scriptKey)).toBe("D:/fixture/training/eureka.py");
    await count.setValue("");
    await buttonByText(wrapper, "开始训练").trigger("click");
    await flushPromises();
    expect(start).toHaveBeenCalledTimes(3);
    expect(start.mock.lastCall?.[0].args).not.toContain("--num-envs");
    const progress = await savedProgress();
    store.state.training = { ...progress, phase: "running" };
    await flushPromises();
    const progressCard = progressRegion().element;
    expect(progressRegion().text()).toContain("打开结果目录");
    expect(progressCard.nextElementSibling).toBe(
      wrapper.get('section[aria-label="域随机化参数"]').element,
    );
    store.state.training = { ...progress, phase: "finished" };
    await flushPromises();
    expect(progressRegion().text()).toBe("训练进度");
    wrapper.unmount();
    host.remove();
    localStorage.removeItem(scriptKey);
  });

  it("previews the latest Eureka checkpoint and supports both publication and temporary ONNX", async () => {
    const eureka = "Microduck-Eureka-StandUp-Flat-v1";
    vi.spyOn(commands, "trainingRounds").mockResolvedValue([
      {
        ...round,
        record: { ...round.record, taskId: eureka, experimentId: "stand-up" },
        checkpoints: [
          ...round.checkpoints,
          { ...round.checkpoints[0], id: "model_25", iteration: 25 },
        ],
        previewModelKind: "hd1910",
        previewStarts: [
          { id: "low-a", label: "深蹲 A" },
          { id: "standing", label: "站姿" },
        ],
      },
    ]);
    const backend = new TestBackend(memoryServoCatalog);
    const { wrapper, host, store } = await mountApp(backend);
    const scene = await commands.officialSceneModel();
    const temporary = {
      id: "temporary:eureka",
      name: "Eureka · 第 25 次更新",
      file: "policy.onnx",
      sourceUrl: "",
      cached: true,
      selected: true,
      size: 100,
      kind: "temporary",
      slot: "walk",
      command: {
        slot: null,
        encoding: null,
        idle: null,
        defaultTwist: [0.25, 0, 0],
        twist: null,
        head: null,
        body: null,
        periodS: null,
        endPhase: null,
        sit: null,
        stand: null,
      },
    } satisfies Awaited<ReturnType<typeof commands.trainingAddTemporaryOnnx>>;
    const add = vi.spyOn(commands, "trainingAddTemporaryOnnx").mockResolvedValue(temporary);
    vi.spyOn(commands, "policyList").mockResolvedValue([temporary]);
    vi.spyOn(commands, "trainingPublicationTargets").mockResolvedValue([
      { id: "hd1910-collection", name: "HD1910 collection", servoModel: "hd1910" },
      { id: "xl330-collection", name: "XL330 collection", servoModel: "xl330" },
    ]);
    const publish = vi.spyOn(commands, "trainingPublish").mockResolvedValue({
      ...temporary,
      id: "training:eureka",
      name: "Eureka latest",
      kind: "training",
    });
    const frame = {
      runId: "run-parent",
      sequence: 0,
      environmentIndex: 0,
      modelKind: "hd1910" as const,
      executionFingerprint: "preview",
      positions: [],
      trunkPosition: [0, 0, 0.05] as [number, number, number],
      trunkQuaternion: [1, 0, 0, 0] as [number, number, number, number],
      frame: scene.defaultFrame,
      previewScene: null,
    };
    const preview = vi.spyOn(commands, "trainingPreview").mockResolvedValue({
      scene,
      frames: [
        frame,
        {
          ...frame,
          sequence: 1,
          trunkPosition: [0, 0, 0.119],
          frame: { ...frame.frame, bodies: [[0, 0, 0.119, 1, 0, 0, 0]] },
        },
      ],
      sampleIntervalMs: 20,
      report: {
        logPath: "logs/preview-test.jsonl",
        runId: "run-parent",
        checkpointId: "model_25",
        policySha256: "test",
        executionFingerprint: "preview",
        command: { twist: [0, 0, 0], head: [0, 0, 0, 0], body: [0, 0, 0], targetDistanceM: null },
        steps: 250,
        policySteps: 250,
        seconds: 5,
        displacementM: [0, 0],
        minHeightM: 0.05,
        maxTiltDeg: 15,
        uprightFraction: 1,
      },
    });
    const machine = await commands.virtualMachineCreate({
      ...store.state.virtualMachines[0],
      name: "预览 HD1910",
      modelKind: "hd1910",
      servoModel: "hd1910",
    });
    store.state.virtualMachines.push(machine);
    await buttonByText(wrapper, "训练").trigger("click");
    await flushPromises();
    expect(field(wrapper, "任务").element).toHaveProperty("value", round.record.taskId);
    expect(wrapper.text()).not.toContain("预览保存点");
    expect(buttonByText(wrapper, "策略发布").attributes("disabled")).toBeUndefined();
    await buttonByText(wrapper, "策略发布").trigger("click");
    await flushPromises();
    expect(field(wrapper, "训练任务").element).toHaveProperty("value", eureka);
    const previewMachine = field(wrapper, "预览模拟机");
    expect(previewMachine.element).toHaveProperty("value", machine.id);
    expect(previewMachine.findAll("option").map((option) => option.attributes("value"))).toEqual(
      store.state.virtualMachines.map(({ id }) => id),
    );
    expect(wrapper.text()).not.toContain("联合数据源");
    expect(wrapper.text()).not.toContain("预览保存点");
    expect(wrapper.text()).toContain("已有保存点");
    const append = field(wrapper, "追加到");
    expect(append.text()).toContain("HD1910 collection");
    expect(append.text()).not.toContain("XL330 collection");
    await append.setValue("hd1910-collection");
    await field(wrapper, "策略名称").setValue("Eureka latest");
    expect(buttonByText(wrapper, "发布").element.disabled).toBe(false);
    await buttonByText(wrapper, "发布").trigger("click");
    await flushPromises();
    expect(publish).toHaveBeenCalledWith(
      "run-parent",
      "model_25",
      "Eureka latest",
      "hd1910-collection",
    );
    await field(wrapper, "起始姿势").setValue("standing");
    await buttonByText(wrapper, "预览").trigger("click");
    await flushPromises();
    expect(preview).toHaveBeenCalledWith({
      runId: "run-parent",
      checkpointId: "model_25",
      virtualMachineId: machine.id,
      startId: "standing",
    });
    expect(store.state.tab).toBe("training");
    expect(viewerSetSimulationFrame).toHaveBeenCalled();
    await vi.waitFor(() =>
      expect(viewerSetSimulationFrame).toHaveBeenLastCalledWith(
        expect.objectContaining({ trunkPosition: [0, 0, 0.119] }),
        true,
      ),
    );
    expect(wrapper.get('section[aria-label="策略发布"]').text()).toContain("预览 5.0 秒");
    await buttonByText(wrapper, "临时添加到 ONNX").trigger("click");
    await flushPromises();
    expect(add).toHaveBeenCalledWith({
      runId: "run-parent",
      checkpointId: "model_25",
      virtualMachineId: machine.id,
    });
    expect(store.state.tab).toBe("training");
    expect(store.state.selectedPolicyId).toBe(temporary.id);
    await buttonByText(wrapper, "ONNX").trigger("click");
    await flushPromises();
    expect(buttonByText(wrapper, "临时 · Eureka · 第 25 次更新").exists()).toBe(true);
    expect(wrapper.get('input[aria-label="前进速度"]').element).toHaveProperty("value", "0.25");
    await buttonByText(wrapper, "开启控制环").trigger("click");
    await flushPromises();
    expect(backend.calls.find(({ name }) => name === "runtime_command")?.payload).toMatchObject({
      request: { kind: "policy", policy_id: temporary.id, input: { twist: [0.25, 0, 0] } },
    });
    wrapper.unmount();
    host.remove();
  });

  it("defaults to the latest checkpoint for the same task and motor", async () => {
    const saved = await savedProgress();
    const latest = {
      ...round,
      progress: saved,
      record: { ...round.record, runId: "run-latest", round: 2 },
      checkpoints: [
        ...round.checkpoints,
        { ...round.checkpoints[0], id: "model_20", iteration: 20 },
      ],
    };
    vi.spyOn(commands, "trainingRounds").mockResolvedValue([
      { ...round, progress: saved },
      {
        ...latest,
        record: { ...latest.record, runId: "run-hd1910", round: 3 },
        progress: { ...saved, metadata: { ...saved.metadata, servoProfile: "hd1910" } },
      },
      latest,
      {
        ...round,
        progress: saved,
        record: { ...round.record, runId: "run-other", experimentId: "other" },
      },
    ]);
    const start = vi.spyOn(commands, "trainingStart").mockRejectedValue(new Error("test stop"));
    const { wrapper, host } = await openTraining();
    expect(field(wrapper, "训练规则").element).toHaveProperty("value", "resume");
    expect(field(wrapper, "训练历史").element).toHaveProperty("value", "walk");
    expect(field(wrapper, "历史轮次（继承或发布）").element).toHaveProperty("value", "run-latest");
    expect(field(wrapper, "历史轮次（继承或发布）").findAll("option")).toHaveLength(3);
    expect(wrapper.text()).not.toContain("Checkpoint");
    await buttonByText(wrapper, "开始训练").trigger("click");
    await flushPromises();
    expect(start).toHaveBeenLastCalledWith(
      expect.objectContaining({
        initialization: {
          mode: "resume",
          parentRunId: "run-latest",
          checkpoint: "model_20",
          resetNormalization: false,
        },
      }),
    );
    const mode = field(wrapper, "训练规则");
    await mode.setValue("fresh");
    expect(field(wrapper, "删除同名训练").element).toHaveProperty("checked", true);
    await field(wrapper, "删除同名训练").setValue(false);
    await field(wrapper, "训练 ID").setValue("other");
    start.mockClear();
    expect(buttonByText(wrapper, "开始训练").attributes("disabled")).toBeUndefined();
    await buttonByText(wrapper, "开始训练").trigger("click");
    expect(start).not.toHaveBeenCalled();
    const message = wrapper.get('[data-message-type="error"]');
    expect(message.text()).toContain("训练 ID 已存在");
    await message.get("button").trigger("click");
    await field(wrapper, "删除同名训练").setValue(true);
    await buttonByText(wrapper, "开始训练").trigger("click");
    expect(start).toHaveBeenCalledWith(
      expect.objectContaining({ experimentId: "other", replaceExistingExperiment: true }),
    );
    await flushPromises();
    await field(wrapper, "训练历史").setValue("other");
    const history = field(wrapper, "历史轮次（继承或发布）");
    expect(history.element).toHaveProperty("value", "run-other");
    expect(history.findAll("option")).toHaveLength(1);
    await mode.setValue("adapt");
    await buttonByText(wrapper, "开始训练").trigger("click");
    await flushPromises();
    expect(start).toHaveBeenLastCalledWith(
      expect.objectContaining({
        experimentId: "other",
        initialization: {
          mode: "adapt",
          parentRunId: "run-other",
          checkpoint: "model_10",
          resetNormalization: false,
        },
      }),
    );
    wrapper.unmount();
    host.remove();
  });

  it("defaults to fresh training for a task without a usable checkpoint", async () => {
    vi.spyOn(commands, "trainingRounds").mockResolvedValue([{ ...round, checkpoints: [] }]);
    const { wrapper, host } = await openTraining();
    expect(field(wrapper, "训练规则").element).toHaveProperty("value", "fresh");
    expect(
      field(wrapper, "训练规则").get('option[value="resume"]').attributes("disabled"),
    ).toBeDefined();
    expect(wrapper.text()).not.toContain("训练历史");
    expect(field(wrapper, "训练 ID").element).toHaveProperty(
      "value",
      expect.stringMatching(/^deepmimic-velstand-[a-f0-9]{7}$/),
    );
    wrapper.unmount();
    host.remove();
  });

  it("previews, temporarily adds and publishes checkpoints while training is active", async () => {
    const progress = await savedProgress();
    vi.spyOn(commands, "trainingRounds").mockResolvedValue([
      {
        ...round,
        record: { ...round.record, runId: "run-active", round: 2 },
        progress: { ...progress, runId: "run-active", step: 2 },
      },
      {
        ...round,
        progress: {
          ...progress,
          runId: round.record.runId,
          phase: "finished",
          message: "示例训练已完成",
          step: 10,
        },
      },
      {
        ...round,
        record: { ...round.record, experimentId: "other", runId: "run-other" },
        progress: {
          ...progress,
          runId: "run-other",
          phase: "finished",
          step: 25,
        },
      },
    ]);
    vi.spyOn(commands, "trainingPublicationTargets").mockResolvedValue([
      { id: "published-xl330", name: "XL330 collection", servoModel: "xl330" },
      { id: "published-hd1910", name: "HD1910 collection", servoModel: "hd1910" },
    ]);
    const publishedPolicy = {
      id: "training:published-a",
      name: "Walk stable",
      file: "Walk stable.onnx",
      sourceUrl: "",
      cached: true,
      selected: false,
      size: 100,
      kind: "training",
      slot: "walk",
      durationS: null,
      command: null,
    } satisfies Awaited<ReturnType<typeof commands.trainingPublish>>;
    const publish = vi.spyOn(commands, "trainingPublish").mockResolvedValue(publishedPolicy);
    const add = vi.spyOn(commands, "trainingAddTemporaryOnnx").mockResolvedValue({
      ...publishedPolicy,
      id: "temporary:active",
      kind: "temporary",
    });
    const scene = await new MemoryBackend(memoryServoCatalog).officialSceneModel();
    const preview = vi.spyOn(commands, "trainingPreview").mockResolvedValue({
      report: {
        logPath: "logs/preview-example.jsonl",
        runId: round.record.runId,
        checkpointId: round.checkpoints[0].id,
        policySha256: "a".repeat(64),
        executionFingerprint: "test-body",
        command: {
          twist: [0.15, 0, 0],
          head: [0, 0, 0, 0],
          body: [0, 0, 0],
          targetDistanceM: null,
        },
        steps: 500,
        policySteps: 500,
        seconds: 10,
        displacementM: [0.2, 0],
        minHeightM: 0.15,
        maxTiltDeg: 10,
        uprightFraction: 0.95,
      },
      scene,
      sampleIntervalMs: 40,
      frames: [],
    });
    const { wrapper, host, store } = await openTraining();
    store.applyTrainingProgress({ ...progress, runId: "run-active", phase: "running", step: 2 });
    await flushPromises();
    expect(publish).not.toHaveBeenCalled();
    expect(buttonByText(wrapper, "策略发布").attributes("disabled")).toBeUndefined();
    expect(field(wrapper, "历史轮次（继承或发布）").attributes("disabled")).toBeUndefined();
    await field(wrapper, "历史轮次（继承或发布）").setValue(round.record.runId);
    await buttonByText(wrapper, "策略发布").trigger("click");
    await flushPromises();
    const page = wrapper.get('section[aria-label="策略发布"]');
    expect(
      page
        .get("header")
        .findAll("button")
        .map((button) => button.text()),
    ).toEqual(["预览", "临时添加到 ONNX", "发布", "返回训练"]);
    expect(page.text()).not.toContain("示例训练已完成");
    expect(page.text()).not.toContain("结果目录");
    expect(page.text()).not.toContain("开始训练");
    expect(page.text()).toContain("step 10");
    const appendTo = field(wrapper, "追加到");
    expect(appendTo.element).toHaveProperty("value", "");
    expect(appendTo.findAll("option").map((option) => option.text())).toEqual([
      "新建发布",
      "XL330 collection",
    ]);
    await buttonByText(wrapper, "预览").trigger("click");
    await flushPromises();
    expect(preview).toHaveBeenCalledWith({
      runId: round.record.runId,
      checkpointId: round.checkpoints[0].id,
      virtualMachineId: "test-xl330",
    });
    expect(page.text()).toContain("预览 10.0 秒，前向位移 0.20 米，直立占比 95%");
    expect(publish).not.toHaveBeenCalled();
    expect(field(wrapper, "策略名称").element).toHaveProperty(
      "value",
      "deepmimic-velstand-aaaaaaa",
    );
    expect(buttonByText(wrapper, "发布").attributes("disabled")).toBeUndefined();
    await field(wrapper, "策略名称").setValue("   ");
    expect(buttonByText(wrapper, "发布").attributes("disabled")).toBeUndefined();
    await field(wrapper, "历史轮次（继承或发布）").setValue("run-active");
    expect(page.text()).toContain("step 2");
    expect(page.text()).not.toContain("直立占比");
    expect(buttonByText(wrapper, "预览").attributes("disabled")).toBeUndefined();
    await buttonByText(wrapper, "预览").trigger("click");
    await flushPromises();
    expect(preview).toHaveBeenLastCalledWith({
      runId: "run-active",
      checkpointId: "model_10",
      virtualMachineId: "test-xl330",
    });
    await buttonByText(wrapper, "临时添加到 ONNX").trigger("click");
    await flushPromises();
    expect(add).toHaveBeenCalledWith({
      runId: "run-active",
      checkpointId: "model_10",
      virtualMachineId: "test-xl330",
    });
    await field(wrapper, "策略名称").setValue("unfinished");
    expect(buttonByText(wrapper, "发布").attributes("disabled")).toBeUndefined();
    await buttonByText(wrapper, "发布").trigger("click");
    await flushPromises();
    expect(publish).toHaveBeenCalledWith("run-active", "model_10", "unfinished", null);
    publish.mockClear();
    await field(wrapper, "训练历史").setValue("other");
    expect(page.text()).toContain("step 25");
    await field(wrapper, "策略名称").setValue("duplicate");
    vi.spyOn(commands, "policyList").mockResolvedValueOnce([
      { ...publishedPolicy, name: "Duplicate" },
    ]);
    await buttonByText(wrapper, "发布").trigger("click");
    await flushPromises();
    expect(publish).not.toHaveBeenCalled();
    expect(page.text()).toContain("已有同名策略");
    await field(wrapper, "策略名称").setValue("Walk stable");
    expect(buttonByText(wrapper, "发布").attributes("disabled")).toBeUndefined();
    await buttonByText(wrapper, "发布").trigger("click");
    await flushPromises();
    expect(publish).toHaveBeenCalledWith("run-other", "model_10", "Walk stable", null);
    expect(wrapper.text()).toContain("已发布：Walk stable");
    await field(wrapper, "追加到").setValue("published-xl330");
    await field(wrapper, "训练历史").setValue(round.record.experimentId);
    await field(wrapper, "历史轮次（继承或发布）").setValue(round.record.runId);
    expect(field(wrapper, "追加到").element).toHaveProperty("value", "published-xl330");
    await field(wrapper, "策略名称").setValue("Walk trained");
    await buttonByText(wrapper, "发布").trigger("click");
    await flushPromises();
    expect(publish).toHaveBeenLastCalledWith(
      round.record.runId,
      "model_10",
      "Walk trained",
      "published-xl330",
    );
    await buttonByText(wrapper, "返回训练").trigger("click");
    expect(wrapper.get('section[aria-label="本地训练"]').text()).toContain("停止");
    wrapper.unmount();
    host.remove();
  });
});
