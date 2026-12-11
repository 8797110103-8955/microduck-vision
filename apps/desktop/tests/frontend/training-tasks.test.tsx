import { flushPromises, type VueWrapper } from "@vue/test-utils";
import { afterEach, describe, expect, it, vi } from "vitest";
import * as commands from "../../generated/types";
import { ScrollArea } from "../../src/components/scroll-area";
import { TestBackend } from "../bridge/test-backend";
import { memoryServoCatalog } from "../fixtures/servoCatalog.fixture";
import { desktopTasks, taskConfiguration } from "../fixtures/taskConfiguration.fixture";
import { buttonByText, mountApp, setupAppTests } from "./app-harness";

const [recordingTask, scriptTask] = desktopTasks;
const deepmimic = recordingTask.taskId;
const eureka = scriptTask.taskId;

function taskField(wrapper: VueWrapper) {
  const row = wrapper.findAll("label").find((label) => label.find("span").text() === "任务");
  if (!row) throw new Error("missing task selector");
  return row;
}

function trainingPage(wrapper: VueWrapper) {
  return wrapper.get('section[aria-label="本地训练"]');
}

function expectLoading(wrapper: VueWrapper) {
  const page = trainingPage(wrapper);
  const field = taskField(wrapper);
  const status = page.get('[role="status"]');
  expect(page.get("header h2").text()).not.toBe("");
  expect(page.get("header").text()).toContain("策略发布");
  expect(status.text()).toBe("正在加载训练…");
  expect(field.element.nextElementSibling).toBe(status.element);
  expect(page.findAll("label").map((label) => label.element)).toEqual([field.element]);
  expect(page.find("input").exists()).toBe(false);
}

describe("registered training tasks", () => {
  setupAppTests();
  afterEach(() => vi.restoreAllMocks());

  it("keeps the header and task field while fetching registered tasks and reuses the list across visits", async () => {
    let resolve!: (tasks: Awaited<ReturnType<typeof commands.trainingTasks>>) => void;
    const query = vi.spyOn(commands, "trainingTasks").mockReturnValue(
      new Promise((done) => {
        resolve = done;
      }),
    );
    const { wrapper, host, store } = await mountApp(new TestBackend(memoryServoCatalog));
    expect(query).toHaveBeenCalledOnce();
    expect(store.state.tab).toBe("home");
    await buttonByText(wrapper, "训练").trigger("click");
    expectLoading(wrapper);
    const selector = taskField(wrapper).get("select");
    expect(selector.element.disabled).toBe(true);
    expect(selector.text()).toBe("正在读取任务…");
    resolve([{ ...recordingTask, label: "Python 注册的显示名" }, scriptTask]);
    await flushPromises();
    const field = taskField(wrapper);
    expect(field.get("select").element).toBe(selector.element);
    expect(field.get("select").attributes("disabled")).toBeUndefined();
    expect(field.findAll("option").map((option) => option.attributes("value"))).toEqual([
      deepmimic,
      eureka,
    ]);
    expect(field.findAll("option")[0].text()).toBe("Python 注册的显示名");
    expect(field.get("select").element).toHaveProperty("value", deepmimic);
    await buttonByText(wrapper, "训练").trigger("click");
    await buttonByText(wrapper, "训练").trigger("click");
    expect(query).toHaveBeenCalledOnce();
    wrapper.unmount();
    host.remove();
  });

  it("waits for parameters, history and reward sources, then switches to Eureka controls", async () => {
    let loadRounds!: (rounds: Awaited<ReturnType<typeof commands.trainingRounds>>) => void;
    let loadClips!: (clips: Awaited<ReturnType<typeof commands.recordingClips>>) => void;
    let loadEureka!: (config: ReturnType<typeof taskConfiguration>) => void;
    const customTaskId = "custom-script-task";
    vi.spyOn(commands, "trainingTasks").mockResolvedValue([
      recordingTask,
      { ...scriptTask, taskId: customTaskId, source: { ...scriptTask.source, label: "外部输入" } },
    ]);
    vi.spyOn(commands, "trainingTaskConfiguration").mockImplementation((id) =>
      id === customTaskId
        ? new Promise((done) => {
            loadEureka = done;
          })
        : Promise.resolve(taskConfiguration(id)),
    );
    vi.spyOn(commands, "trainingRounds").mockReturnValue(
      new Promise((done) => {
        loadRounds = done;
      }),
    );
    vi.spyOn(commands, "recordingClips").mockReturnValue(
      new Promise((done) => {
        loadClips = done;
      }),
    );
    const { wrapper, host } = await mountApp(new TestBackend(memoryServoCatalog));
    await buttonByText(wrapper, "训练").trigger("click");
    await flushPromises();
    expectLoading(wrapper);
    expect(buttonByText(wrapper, "基线对照").element.disabled).toBe(true);
    expect(buttonByText(wrapper, "策略发布").element.disabled).toBe(true);
    loadRounds([]);
    await flushPromises();
    expectLoading(wrapper);
    loadClips([]);
    await flushPromises();
    expect(trainingPage(wrapper).text()).toContain("奖励来源");
    expect(trainingPage(wrapper).text()).toContain("随机种子");
    expect(trainingPage(wrapper).text()).not.toContain("数据源脚本");

    const selector = taskField(wrapper).get("select");
    await selector.setValue(customTaskId);
    expectLoading(wrapper);
    expect(taskField(wrapper).get("select").element).toBe(selector.element);
    expect(selector.element.value).toBe(customTaskId);
    expect(selector.element.disabled).toBe(false);
    const config = taskConfiguration(customTaskId);
    loadEureka({ ...config, parameters: config.parameters.filter(({ key }) => key !== "seed") });
    await flushPromises();
    expect(trainingPage(wrapper).text()).toContain("外部输入");
    expect(trainingPage(wrapper).text()).toContain("迭代数");
    expect(trainingPage(wrapper).text()).not.toContain("奖励来源");
    expect(trainingPage(wrapper).text()).not.toContain("随机种子");
    wrapper.unmount();
    host.remove();
  });

  it.each(["无法启动 uv", "ModuleNotFoundError: mjlab", "empty"])(
    "keeps the header and inactive task field with an environment error for %s",
    async (reason) => {
      const query = vi.spyOn(commands, "trainingTasks");
      if (reason === "empty") query.mockResolvedValue([]);
      else query.mockRejectedValue(new Error(reason));
      const { wrapper, host } = await mountApp(new TestBackend(memoryServoCatalog));
      await buttonByText(wrapper, "训练").trigger("click");
      const page = trainingPage(wrapper);
      const message = page.get('[role="alert"]').text();
      expect(message).toContain("请排查 Python 环境");
      expect(message).toContain(reason === "empty" ? "未返回已注册的任务" : reason);
      expect(taskField(wrapper).get("select").element.disabled).toBe(true);
      expect(page.get("header").text()).toContain("策略发布");
      expect(page.find("input").exists()).toBe(false);
      wrapper.unmount();
      host.remove();
    },
  );

  it("allows a different registered task to be selected after a configuration error", async () => {
    vi.spyOn(commands, "trainingTaskConfiguration").mockImplementation(async (id) => {
      if (id === deepmimic) throw new Error("参数读取失败");
      return taskConfiguration(id);
    });
    const { wrapper, host } = await mountApp(new TestBackend(memoryServoCatalog));
    await buttonByText(wrapper, "训练").trigger("click");
    await flushPromises();
    const page = trainingPage(wrapper);
    expect(page.get('[role="alert"]').text()).toContain("参数读取失败");
    expect(page.find("input").exists()).toBe(false);
    await taskField(wrapper).get("select").setValue(eureka);
    await flushPromises();
    expect(page.text()).toContain("数据源脚本");
    expect(page.find('[role="alert"]').exists()).toBe(false);
    wrapper.unmount();
    host.remove();
  });

  it("uses the task as the only entry point and keeps the entire form inside ScrollArea", async () => {
    const { wrapper, host } = await mountApp(new TestBackend(memoryServoCatalog));
    await buttonByText(wrapper, "训练").trigger("click");
    await flushPromises();
    const page = trainingPage(wrapper);
    const scroll = page.getComponent(ScrollArea);
    expect(scroll.find("header").exists()).toBe(true);
    expect(scroll.findAll("label")[0].find("span").text()).toBe("任务");
    expect(page.text()).not.toContain("训练方式");
    expect(taskField(wrapper).get("select").attributes("disabled")).toBeUndefined();
    expect(page.text()).toContain("奖励来源");
    expect(taskField(wrapper).find('option[value="Mjlab-Velocity-Flat-MicroDuck"]').exists()).toBe(
      false,
    );
    const form = scroll.text();
    expect(form).toContain("开始训练");
    expect(form).not.toContain("任务配置");
    wrapper.unmount();
    host.remove();
  });
});
