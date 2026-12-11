import { mount, flushPromises } from "@vue/test-utils";
import { afterEach, describe, expect, it, vi } from "vitest";
import { defineComponent } from "vue";
import * as commands from "../../generated/types";
import { useTaskConfiguration } from "../../src/features/training/task-configuration";
import { taskConfiguration } from "../fixtures/taskConfiguration.fixture";

const ConfigurationHarness = defineComponent({
  props: { taskId: { type: String, required: true } },
  setup(props) {
    const { configuration, loading, error } = useTaskConfiguration(() => props.taskId);
    return () => (
      <output>{loading.value ? "loading" : (error.value ?? configuration.value?.algorithm)}</output>
    );
  },
});

describe("selected task configuration", () => {
  afterEach(() => vi.restoreAllMocks());

  it("discards an older response after changing task and reuses a loaded task", async () => {
    let resolve!: (value: Awaited<ReturnType<typeof commands.trainingTaskConfiguration>>) => void;
    const query = vi
      .spyOn(commands, "trainingTaskConfiguration")
      .mockReturnValueOnce(
        new Promise((done) => {
          resolve = done;
        }),
      )
      .mockResolvedValue({ ...taskConfiguration("task-b"), algorithm: "B" });
    const wrapper = mount(ConfigurationHarness, {
      props: { taskId: "task-a" },
    });
    await wrapper.setProps({ taskId: "task-b" });
    await flushPromises();
    resolve({ ...taskConfiguration("task-a"), algorithm: "STALE" });
    await flushPromises();
    expect(wrapper.text()).not.toContain("STALE");
    await wrapper.setProps({ taskId: "task-a" });
    await flushPromises();
    expect(wrapper.text()).toContain("STALE");
    expect(query).toHaveBeenCalledTimes(2);
    wrapper.unmount();
  });

  it("clears the previous configuration when a query fails", async () => {
    const query = vi
      .spyOn(commands, "trainingTaskConfiguration")
      .mockResolvedValue(taskConfiguration("task-a"));
    const wrapper = mount(ConfigurationHarness, {
      props: { taskId: "task-a" },
    });
    await flushPromises();
    query.mockRejectedValue(new Error("unknown task"));
    await wrapper.setProps({ taskId: "missing-task" });
    await flushPromises();
    expect(query).toHaveBeenLastCalledWith("missing-task");
    expect(wrapper.text()).toContain("unknown task");
    wrapper.unmount();
  });
});
