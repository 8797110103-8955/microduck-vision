import * as commands from "../../../generated/types";
import { ref, shallowRef, watch } from "vue";

export function useTaskConfiguration(task: () => string) {
  const configuration = shallowRef<Awaited<
    ReturnType<typeof commands.trainingTaskConfiguration>
  > | null>(null);
  const loading = ref(false);
  const error = ref<string | null>(null);
  const cache = new Map<string, NonNullable<typeof configuration.value>>();
  watch(
    task,
    async (taskId, _, onCleanup) => {
      let current = true;
      onCleanup(() => {
        current = false;
      });
      configuration.value = null;
      error.value = null;
      loading.value = false;
      if (!taskId) return;
      const key = taskId;
      const cached = cache.get(key);
      if (cached) {
        configuration.value = cached;
        return;
      }
      loading.value = true;
      try {
        const result = await commands.trainingTaskConfiguration(taskId);
        cache.set(key, result);
        if (current) configuration.value = result;
      } catch (reason) {
        if (current) error.value = reason instanceof Error ? reason.message : String(reason);
      } finally {
        if (current) loading.value = false;
      }
    },
    { immediate: true },
  );
  return { configuration, loading, error };
}
