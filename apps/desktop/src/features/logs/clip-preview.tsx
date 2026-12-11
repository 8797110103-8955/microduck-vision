import { computed, defineComponent, onMounted, onScopeDispose, ref, shallowRef, watch } from "vue";
import { useIntervalFn } from "@vueuse/core";
import { recordingClipPreview } from "../../../generated/types";
import { OfficialDuckStage } from "../../components/duck-stage";
import style from "./style.module.scss";

export const clipTimeToleranceS = 1e-8;

export const ClipPreview = defineComponent(
  (props: {
    recordingId: string;
    intervalId: string;
    frames: number;
    controlS: number;
    start: number;
    end: number;
    onSetStart: (time: number) => void;
    onSetEnd: (time: number) => void;
  }) => {
    const preview = shallowRef<Awaited<ReturnType<typeof recordingClipPreview>>>();
    const error = ref("");
    const cursor = ref(0);
    const time = computed(() => cursor.value * props.controlS);
    const first = computed(() => Math.ceil((props.start - clipTimeToleranceS) / props.controlS));
    const last = computed(() => Math.floor((props.end + clipTimeToleranceS) / props.controlS));
    const canPlay = computed(
      () => first.value >= 0 && last.value < props.frames && last.value > first.value,
    );
    const selectedRange = computed(() => {
      if (!canPlay.value) return;
      const end = props.frames - 1;
      return {
        left: `${(first.value / end) * 100}%`,
        right: `${((end - last.value) / end) * 100}%`,
      };
    });
    const rendered = computed(() => {
      const frames = preview.value?.frames;
      if (!frames?.length) return;
      return (
        frames.findLast((frame) => frame.timeS <= time.value + clipTimeToleranceS) ?? frames[0]
      );
    });
    let active = true;
    let startedAt = 0;
    let startedFrame = 0;
    const playback = useIntervalFn(
      () => {
        const framesPlayed = Math.floor((performance.now() - startedAt) / (props.controlS * 1000));
        cursor.value = Math.min(last.value, startedFrame + framesPlayed);
        if (cursor.value >= last.value) playback.pause();
      },
      20,
      { immediate: false },
    );
    watch([first, last], () => playback.pause());

    onMounted(async () => {
      try {
        const result = await recordingClipPreview(props.recordingId, props.intervalId);
        if (active) preview.value = result;
      } catch (reason) {
        if (active) error.value = reason instanceof Error ? reason.message : String(reason);
      }
    });
    onScopeDispose(() => {
      active = false;
      playback.pause();
    });

    const toggle = () => {
      if (playback.isActive.value) {
        playback.pause();
        return;
      }
      if (!canPlay.value) return;
      if (cursor.value < first.value || cursor.value >= last.value) cursor.value = first.value;
      startedFrame = cursor.value;
      startedAt = performance.now();
      playback.resume();
    };

    return () => (
      <section class={style.clipPreview} aria-label="片段预览">
        {error.value ? (
          <p role="alert" class={style.error}>
            {error.value}
          </p>
        ) : !preview.value ? (
          <p role="status">正在载入预览…</p>
        ) : (
          <>
            <div class={style.clipViewer}>
              <OfficialDuckStage
                view={{
                  scene: preview.value.scene,
                  frame: rendered.value && {
                    kind: "simulation",
                    value: rendered.value,
                    preserveWorld: true,
                  },
                  worldPositions: [
                    [
                      -(preview.value.frames[0]?.trunkPosition[0] ?? 0),
                      -(preview.value.frames[0]?.trunkPosition[1] ?? 0),
                      0,
                    ],
                  ],
                  worldPoses: [],
                  selected: 0,
                  labels: [],
                  markers: [],
                  highlightBodies: [],
                  debug: false,
                  isolatedCamera: true,
                  tabs: [],
                }}
                onReady={() => {}}
                onDefaultPose={() => {}}
                onSelectDuck={() => {}}
              />
            </div>
            <div class={style.clipTimeline}>
              <button
                type="button"
                onClick={toggle}
                disabled={!canPlay.value && !playback.isActive.value}
              >
                {playback.isActive.value ? "暂停" : "播放所选片段"}
              </button>
              <div class={style.clipScrubber}>
                <input
                  type="range"
                  aria-label="回放位置"
                  aria-valuetext={`${time.value.toFixed(2)} 秒`}
                  min={0}
                  max={props.frames - 1}
                  value={cursor.value}
                  onInput={(event) => {
                    if (!(event.target instanceof HTMLInputElement)) return;
                    playback.pause();
                    cursor.value = event.target.valueAsNumber;
                  }}
                />
                <div class={style.clipTrack} aria-hidden="true">
                  {selectedRange.value && <span style={selectedRange.value} />}
                </div>
              </div>
              <output>{time.value.toFixed(2)} 秒</output>
              <button
                type="button"
                disabled={last.value - cursor.value < 2}
                onClick={() => props.onSetStart(time.value)}
              >
                设为起点
              </button>
              <button
                type="button"
                disabled={cursor.value - first.value < 2}
                onClick={() => props.onSetEnd(time.value)}
              >
                设为终点
              </button>
            </div>
          </>
        )}
      </section>
    );
  },
  {
    props: [
      "recordingId",
      "intervalId",
      "frames",
      "controlS",
      "start",
      "end",
      "onSetStart",
      "onSetEnd",
    ],
  },
);
