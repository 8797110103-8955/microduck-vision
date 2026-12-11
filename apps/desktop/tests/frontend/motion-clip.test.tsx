import { flushPromises, mount } from "@vue/test-utils";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import * as commands from "../../generated/types";
import { MotionClipEditor } from "../../src/features/logs/motion-clip";

vi.mock("../../src/components/duck-stage", () => ({
  OfficialDuckStage: { render: () => null },
}));

function scan(id = "recording-a"): Awaited<ReturnType<typeof commands.recordingClipIntervals>> {
  return {
    recording_id: id,
    mcap_sha256: "a".repeat(64),
    frames_read: 154,
    excluded_reasons: {},
    read_failure: null,
    intervals: [
      {
        id: `${id}-0`,
        body_id: "official",
        model_kind: "xl330",
        control_s: 0.02,
        segment_id: 0,
        execution_generation: 1,
        first_frame: 0,
        last_frame: 52,
        first_simulation_s: 0.02,
        last_simulation_s: 1.06,
        frames: 53,
        excluded_reasons: {},
      },
      {
        id: `${id}-53`,
        body_id: "official",
        model_kind: "xl330",
        control_s: 0.02,
        segment_id: 1,
        execution_generation: 2,
        first_frame: 53,
        last_frame: 153,
        first_simulation_s: 2,
        last_simulation_s: 4,
        frames: 101,
        excluded_reasons: {},
      },
    ],
  };
}

const request: Parameters<typeof commands.recordingClipSave>[0] = {
  recording_id: "recording-a",
  interval_id: "recording-a-0",
  start_s: 0,
  end_s: 1.04,
  name: "Walk 片段",
};

const clip = {
  id: "clip-a",
  name: request.name,
  recording_id: request.recording_id,
  body_id: "official",
  frames: 53,
  duration_s: 1.04,
  control_s: 0.02,
  model_kind: "xl330",
} satisfies Awaited<ReturnType<typeof commands.recordingClips>>[number];

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((done) => {
    resolve = done;
  });
  return { promise, resolve };
}

describe("Recording clips", () => {
  const mounted: ReturnType<typeof mount>[] = [];
  const panel = async () => {
    const wrapper = mount(MotionClipEditor, {
      props: { recordingId: "recording-a", recordingName: "Walk" },
    });
    mounted.push(wrapper);
    await flushPromises();
    return wrapper;
  };

  beforeEach(() => {
    vi.spyOn(commands, "recordingClipIntervals").mockImplementation(async (id) => scan(id));
    vi.spyOn(commands, "recordingClipPreview").mockResolvedValue({
      scene: {
        model: { bodies: [], joints: [], trunkHeight: 0, headCamera: null },
        defaultFrame: { bodies: [], markers: [] },
        meshDir: "",
      },
      frames: Array.from({ length: 101 }, (_, index) => ({
        timeS: index * 0.02,
        frame: { bodies: [], markers: [] },
        trunkPosition: [0, 0, 0],
        trunkQuaternion: [1, 0, 0, 0],
      })),
    });
    vi.spyOn(commands, "recordingClips").mockResolvedValue([]);
    vi.spyOn(commands, "recordingClipSave").mockResolvedValue(clip);
    vi.spyOn(commands, "recordingClipOpen").mockResolvedValue(null);
  });

  afterEach(() => {
    for (const wrapper of mounted.splice(0)) wrapper.unmount();
    vi.restoreAllMocks();
  });

  it("resets interval bounds and saves one method-independent clip", async () => {
    const pending = deferred<typeof clip>();
    vi.mocked(commands.recordingClipSave).mockReturnValue(pending.promise);
    const wrapper = await panel();
    const inputs = wrapper.findAll('input:not([type="range"])');
    expect(inputs.map((input) => input.element.value)).toEqual(["Walk 片段", "0", "1.04"]);
    await inputs[1].setValue("0.2");
    await wrapper.get("select").setValue("recording-a-53");
    await flushPromises();
    expect(inputs.map((input) => input.element.value)).toEqual(["Walk 片段", "0", "2"]);
    await wrapper.get("form").trigger("submit");
    await wrapper.get("form").trigger("submit");
    expect(commands.recordingClipSave).toHaveBeenCalledOnce();
    expect(commands.recordingClipSave).toHaveBeenCalledWith({
      ...request,
      interval_id: "recording-a-53",
      end_s: 2,
    });
    expect(wrapper.get("fieldset").element.disabled).toBe(true);
    pending.resolve(clip);
    await flushPromises();
    expect(wrapper.get("fieldset").element.disabled).toBe(false);
    expect(wrapper.get("li").text()).toContain("Walk 片段");
    await wrapper.get("li button").trigger("click");
    expect(commands.recordingClipOpen).toHaveBeenCalledWith(clip.id);
  });

  it("rejects a one-frame range and permits a retry after a save error", async () => {
    const wrapper = await panel();
    const end = wrapper.findAll('input:not([type="range"])')[2];
    await end.setValue("0.01");
    await wrapper.get("form").trigger("submit");
    expect(wrapper.get('[role="alert"]').text()).toContain("至少包含两帧");
    expect(commands.recordingClipSave).not.toHaveBeenCalled();
    await end.setValue("0.02");
    vi.mocked(commands.recordingClipSave).mockRejectedValueOnce("Recording changed");
    await wrapper.get("form").trigger("submit");
    await flushPromises();
    expect(wrapper.get('[role="alert"]').text()).toContain("Recording changed");
    await wrapper.get("form").trigger("submit");
    await flushPromises();
    expect(commands.recordingClipSave).toHaveBeenCalledTimes(2);
  });

  it("uses the scrubbed start and end frames in the clip request", async () => {
    const wrapper = await panel();
    const timeline = wrapper.get('input[aria-label="回放位置"]');
    const button = (label: string) =>
      wrapper.findAll("button").find((item) => item.text() === label)!;
    expect(commands.recordingClipPreview).toHaveBeenCalledWith("recording-a", "recording-a-0");
    expect(timeline.attributes("max")).toBe("52");
    await timeline.setValue("10");
    await button("设为起点").trigger("click");
    await timeline.setValue("30");
    await button("设为终点").trigger("click");
    expect(timeline.attributes("aria-valuetext")).toBe("0.60 秒");
    await wrapper.get("form").trigger("submit");
    expect(commands.recordingClipSave).toHaveBeenCalledWith({
      ...request,
      start_s: 0.2,
      end_s: 0.6,
    });
  });

  it("keeps the rounded full-clip endpoint inside native form bounds", async () => {
    const report = scan();
    report.intervals[0].last_simulation_s = 7.039999999999872;
    report.intervals[0].frames = 352;
    vi.mocked(commands.recordingClipIntervals).mockResolvedValue(report);
    const wrapper = await panel();
    const end = wrapper.findAll("input")[2];
    expect(end.element.value).toBe("7.02");
    expect(Number(end.attributes("max"))).toBeGreaterThanOrEqual(Number(end.element.value));
    expect(end.element.checkValidity()).toBe(true);
    await wrapper.get("form").trigger("submit");
    expect(commands.recordingClipSave).toHaveBeenCalledWith(
      expect.objectContaining({ end_s: 7.02 }),
    );
  });

  it("ignores an older scan after the recording changes", async () => {
    const previous = deferred<ReturnType<typeof scan>>();
    vi.mocked(commands.recordingClipIntervals).mockReturnValueOnce(previous.promise);
    const wrapper = await panel();
    await wrapper.setProps({ recordingId: "recording-b", recordingName: "Turn" });
    await flushPromises();
    previous.resolve(scan());
    await flushPromises();
    expect(wrapper.get("select").element.value).toBe("recording-b-0");
    expect(wrapper.get("input").element.value).toBe("Turn 片段");
  });
});
