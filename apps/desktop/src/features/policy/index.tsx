import * as commands from "../../../generated/types";
import { defineComponent, onMounted, ref, shallowRef } from "vue";
import { useEventListener } from "@vueuse/core";
import { openUrl } from "@tauri-apps/plugin-opener";
import { useDesktopStore } from "../../store";
import style from "./style.module.scss";

const isLocal = (id: string) => id.startsWith("training:") || id.startsWith("temporary:");

export const PolicyPage = defineComponent(() => {
  const store = useDesktopStore();
  const busy = ref<string | null>(null);
  const refreshing = ref(false);
  const error = ref<string | null>(null);
  const refreshButton = shallowRef<HTMLButtonElement>();

  const refresh = async (list = commands.policyList) => {
    if (refreshing.value) return;
    refreshing.value = true;
    try {
      store.state.policies = await list();
      error.value = null;
    } catch (reason) {
      error.value = reason instanceof Error ? reason.message : String(reason);
    } finally {
      refreshing.value = false;
    }
  };

  const download = async (id: string) => {
    busy.value = id;
    try {
      await commands.policyDownload(id);
      await refresh();
      error.value = null;
    } catch (reason) {
      error.value = reason instanceof Error ? reason.message : String(reason);
    } finally {
      busy.value = null;
    }
  };

  const openSource = async (url: string) => {
    try {
      const hasTauriRuntime = "__TAURI_INTERNALS__" in globalThis || "__TAURI__" in globalThis;
      if (hasTauriRuntime) {
        await openUrl(url);
      } else {
        window.open(url, "_blank", "noopener,noreferrer");
      }
    } catch (reason) {
      error.value = reason instanceof Error ? reason.message : String(reason);
    }
  };

  onMounted(() => {
    if (!store.state.policies.some((policy) => !isLocal(policy.id)))
      void refresh(commands.policyRefresh);
  });
  useEventListener(refreshButton, "click", () => void refresh(commands.policyRefresh));
  const PolicyDownloadButton = defineComponent({
    props: {
      policyId: { type: String, required: true },
    },
    setup(props) {
      const button = shallowRef<HTMLButtonElement>();
      useEventListener(button, "click", () => void download(props.policyId));
      return () => (
        <button
          ref={button}
          type="button"
          disabled={busy.value !== null || refreshing.value}
          class={style.primary}
        >
          {busy.value === props.policyId ? "下载中…" : "下载"}
        </button>
      );
    },
  });

  return () => (
    <div class={[style.page, style.policyPage]}>
      <header class={style.policyHeader}>
        <div>
          <h1>策略</h1>
          <p>查看官方和本地训练的 ONNX 文件。</p>
        </div>
        <button
          ref={refreshButton}
          type="button"
          disabled={busy.value !== null || refreshing.value}
        >
          {refreshing.value ? "刷新中…" : "刷新"}
        </button>
      </header>

      <section class={style.policyCard}>
        <div class={style.cardTitle}>
          <h2>ONNX 策略</h2>
          <span>
            {store.state.policies.filter((policy) => policy.cached && !isLocal(policy.id)).length}{" "}
            个官方策略已缓存
          </span>
        </div>
        {error.value && <p class={style.error}>{error.value}</p>}
        <div class={style.policyList}>
          {store.state.policies
            .filter((policy) => policy.kind !== "temporary")
            .map((policy) => (
              <article class={style.policyRow}>
                <div class={style.policyMain}>
                  {isLocal(policy.id) ? (
                    <span>
                      {policy.name} · <code>{policy.file}</code>
                    </span>
                  ) : (
                    <button
                      type="button"
                      class={style.external}
                      onClick={() =>
                        void openSource(policy.sourceUrl.replace("/resolve/main/", "/blob/main/"))
                      }
                      title="打开模型页面"
                    >
                      <code>{policy.file}</code>
                    </button>
                  )}
                </div>
                <div class={style.policyActions}>
                  {isLocal(policy.id) ? (
                    <span class={style.cachedLabel}>本地训练</span>
                  ) : policy.cached ? (
                    <span class={style.cachedLabel}>已缓存</span>
                  ) : (
                    <PolicyDownloadButton policyId={policy.id} />
                  )}
                </div>
              </article>
            ))}
        </div>
      </section>
    </div>
  );
});
