import { computed, defineComponent, onScopeDispose, ref, watch } from "vue";
import * as commands from "../../../generated/types";
import { Select } from "../../components/select";
import { ClipPreview, clipTimeToleranceS } from "./clip-preview";
import style from "./style.module.scss";

const timeText = (time: number) => String(Number(time.toFixed(8)));
const message = (reason: unknown) => (reason instanceof Error ? reason.message : String(reason));

export const MotionClipEditor = defineComponent({
  props: {
    recordingId: { type: String, required: true },
    recordingName: { type: String, required: true },
  },
  setup(props) {
    const report = ref<Awaited<ReturnType<typeof commands.recordingClipIntervals>>>();
    const clips = ref<Awaited<ReturnType<typeof commands.recordingClips>>>([]);
    const intervalId = ref("");
    const name = ref("");
    const start = ref("0");
    const end = ref("");
    const loading = ref(false);
    const saving = ref(false);
    const error = ref("");
    let epoch = 0;
    onScopeDispose(() => epoch++);

    const interval = computed(() =>
      report.value?.intervals.find((item) => item.id === intervalId.value),
    );
    const duration = computed(() => {
      const item = interval.value;
      return item ? item.last_simulation_s - item.first_simulation_s : 0;
    });
    const selectInterval = (id: string) => {
      intervalId.value = id;
      start.value = "0";
      end.value = timeText(duration.value);
    };

    watch(
      () => props.recordingId,
      async (id) => {
        const token = ++epoch;
        report.value = undefined;
        clips.value = [];
        error.value = "";
        loading.value = true;
        saving.value = false;
        name.value = `${props.recordingName} 片段`;
        const [scan, saved] = await Promise.allSettled([
          commands.recordingClipIntervals(id),
          commands.recordingClips(id),
        ]);
        if (token !== epoch) return;
        if (scan.status === "fulfilled") {
          report.value = scan.value;
          selectInterval(scan.value.intervals.find((item) => item.frames >= 2)?.id ?? "");
        }
        if (saved.status === "fulfilled") clips.value = saved.value;
        error.value = [scan, saved]
          .filter((result) => result.status === "rejected")
          .map((result) => message(result.reason))
          .join("；");
        loading.value = false;
      },
      { immediate: true },
    );

    const submit = async (event: Event) => {
      event.preventDefault();
      if (loading.value || saving.value || report.value?.read_failure) return;
      const item = interval.value;
      const from = Number(start.value);
      const to = Number(end.value);
      if (
        !item ||
        !name.value.trim() ||
        !start.value.trim() ||
        !end.value.trim() ||
        !Number.isFinite(from) ||
        !Number.isFinite(to) ||
        from < 0 ||
        to > duration.value + clipTimeToleranceS ||
        Math.floor((to + clipTimeToleranceS) / item.control_s) <=
          Math.ceil((from - clipTimeToleranceS) / item.control_s)
      ) {
        error.value = "请填写名称，并选择至少包含两帧的时间范围。";
        return;
      }
      const token = epoch;
      error.value = "";
      saving.value = true;
      try {
        const clip = await commands.recordingClipSave({
          recording_id: props.recordingId,
          interval_id: item.id,
          name: name.value.trim(),
          start_s: from,
          end_s: to,
        });
        if (token === epoch) clips.value = [clip, ...clips.value];
      } catch (reason) {
        if (token === epoch) error.value = message(reason);
      } finally {
        if (token === epoch) saving.value = false;
      }
    };

    const openClip = async (id: string) => {
      const token = epoch;
      try {
        await commands.recordingClipOpen(id);
      } catch (reason) {
        if (token === epoch) error.value = message(reason);
      }
    };

    return () => (
      <section class={style.clipEditor} aria-label="截取动作片段">
        <h2>截取动作片段</h2>
        {loading.value && <p role="status">正在读取轨迹区间…</p>}
        {error.value && (
          <p role="alert" class={style.error}>
            {error.value}
          </p>
        )}
        {report.value?.read_failure && (
          <p role="alert" class={style.error}>
            录制读取失败，最后可靠帧为 {report.value.read_failure.last_reliable_frame ?? "无"}。
            {report.value.read_failure.reason}
          </p>
        )}
        {!loading.value && report.value && !interval.value && <p>没有可截取的连续区间。</p>}
        <form onSubmit={(event) => void submit(event)}>
          <fieldset disabled={loading.value || saving.value} class={style.clipFields}>
            <label>
              名称
              <input
                value={name.value}
                required
                onInput={(e) => (name.value = e.currentTarget.value)}
              />
            </label>
            <label>
              连续区间
              <Select
                value={intervalId.value}
                onChange={(e: Event) => {
                  if (e.currentTarget instanceof HTMLSelectElement)
                    selectInterval(e.currentTarget.value);
                }}
              >
                {report.value?.intervals.map((item) => (
                  <option key={item.id} value={item.id} disabled={item.frames < 2}>
                    帧 {item.first_frame}–{item.last_frame} · {item.frames} 帧
                  </option>
                ))}
              </Select>
            </label>
            <label>
              起始时间（秒）
              <input
                type="number"
                min="0"
                max={duration.value + clipTimeToleranceS}
                step="any"
                required
                value={start.value}
                onInput={(e) => (start.value = e.currentTarget.value)}
              />
            </label>
            <label>
              结束时间（秒）
              <input
                type="number"
                min="0"
                max={duration.value + clipTimeToleranceS}
                step="any"
                required
                value={end.value}
                onInput={(e) => (end.value = e.currentTarget.value)}
              />
            </label>
            {interval.value && !report.value?.read_failure && (
              <ClipPreview
                key={`${props.recordingId}:${interval.value.id}`}
                recordingId={props.recordingId}
                intervalId={interval.value.id}
                frames={interval.value.frames}
                controlS={interval.value.control_s}
                start={Number(start.value)}
                end={Number(end.value)}
                onSetStart={(time) => (start.value = timeText(time))}
                onSetEnd={(time) => (end.value = timeText(time))}
              />
            )}
            <button type="submit" disabled={!interval.value || Boolean(report.value?.read_failure)}>
              {saving.value ? "正在保存…" : "保存片段"}
            </button>
          </fieldset>
        </form>
        <h3>已保存片段</h3>
        <ul class={style.clipResults}>
          {clips.value.map((clip) => (
            <li key={clip.id}>
              <span>
                {clip.name} · {clip.frames} 帧 · {clip.duration_s.toFixed(2)} 秒
              </span>
              <button type="button" onClick={() => void openClip(clip.id)}>
                打开片段
              </button>
            </li>
          ))}
        </ul>
        {!loading.value && clips.value.length === 0 && <p>暂无片段</p>}
      </section>
    );
  },
});
