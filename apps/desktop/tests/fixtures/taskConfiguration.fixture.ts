import type * as commands from "../../generated/types";

export const desktopTasks = [
  {
    taskId: "Microduck-DeepMimic-Velstand-Flat-v1",
    label: "DeepMimic · 行走模仿",
    source: { kind: "recording", label: "奖励来源", nameSuffix: "-deepmimic" },
    recipe: "deepmimic",
    experimentPrefix: "deepmimic",
    baseline: { recipe: "ppo-baseline", label: "PPO 基线" },
    recordedPreview: false,
  },
  {
    taskId: "Microduck-Eureka-StandUp-Flat-v1",
    label: "Eureka · 起立",
    source: {
      kind: "script",
      label: "数据源脚本",
      parameterKey: "eureka_source",
      placeholder: "自定义的数据源提供脚本，默认 ./training/eureka.py",
      storageKey: "microduck.training.eureka-source",
    },
    recipe: "eureka",
    experimentPrefix: "eureka-velstand",
    baseline: null,
    recordedPreview: true,
  },
] satisfies Awaited<ReturnType<typeof commands.trainingTasks>>;

export function taskConfiguration(
  taskId: string,
): Awaited<ReturnType<typeof commands.trainingTaskConfiguration>> {
  const appTask = taskId.startsWith("Microduck-");
  const numEnvs = appTask ? 6912 : 64;
  const iterations = taskId.startsWith("Microduck-Eureka-") ? 30 : 100;
  return {
    taskId,
    runner: "fixture.Runner",
    algorithm: "PPO",
    maxIterations: iterations,
    training: {
      numEnvs,
      controlHz: 50,
      episodeLengthS: 20,
      terrain: "plane",
      json: '{"mode":"training"}',
    },
    play: {
      numEnvs: 1,
      controlHz: 50,
      episodeLengthS: 40,
      terrain: "plane",
      json: '{"mode":"play"}',
    },
    rlJson: '{"algorithm":"PPO"}',
    parameters: [
      ...[
        {
          key: "num_envs",
          label: "并行环境数",
          flag: "--num-envs",
          defaultValue: numEnvs,
          defaultSource: "application",
          minimum: 1,
          maximum: 4294967295,
        },
        {
          key: "iterations",
          label: "迭代数",
          flag: "--iterations",
          defaultValue: iterations,
          defaultSource: "task",
          minimum: 1,
          maximum: 4294967295,
        },
        {
          key: "seed",
          label: "随机种子",
          flag: "--seed",
          defaultValue: 0,
          defaultSource: "task",
          minimum: 0,
          maximum: 2147483647,
        },
      ].map((field) => ({ ...field, kind: "integer" as const, choices: [], help: null })),
      {
        key: "eureka_source",
        label: null,
        flag: "--eureka-source",
        kind: "path",
        defaultValue: "./training/eureka.py",
        defaultSource: "method",
        minimum: null,
        maximum: null,
        choices: [],
        help: null,
      },
    ],
  };
}
