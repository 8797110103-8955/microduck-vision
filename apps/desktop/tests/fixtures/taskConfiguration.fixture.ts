import type * as commands from "../../generated/types";

export const desktopTasks = [
  {
    taskId: "Microduck-DeepMimic-Velstand-Flat-v1",
    label: "DeepMimic · 行走模仿",
    source: {
      kind: "recording",
      label: "奖励来源",
      nameSuffix: "-deepmimic",
      recordingFlag: "--deepmimic-recording",
      clipFlag: "--deepmimic-clip-id",
    },
    recipe: "deepmimic",
    experimentPrefix: "deepmimic",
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
    recordedPreview: true,
  },
] satisfies Awaited<ReturnType<typeof commands.trainingTasks>>;

export function taskConfiguration(
  taskId: string,
): Awaited<ReturnType<typeof commands.trainingTaskConfiguration>> {
  const appTask = taskId.startsWith("Microduck-");
  const numEnvs = appTask ? 6912 : 64;
  const iterations = appTask ? 30 : 100;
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
    randomization: appTask
      ? [{ key: "vin", label: "BAM 供电电压", minimum: 6.5, maximum: 8.2, unit: "V" }]
      : [],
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
          defaultValue: 42,
          defaultSource: "task",
          minimum: 0,
          maximum: 2147483647,
        },
      ].map((field) => ({
        ...field,
        kind: "integer" as const,
        choices: [],
        choiceLabels: {},
        help: null,
      })),
      ...[
        {
          key: "report_env_origins",
          flag: "--report-env-origins",
        },
        {
          key: "live_preview",
          flag: "--live-preview",
        },
      ].map((field) => ({
        ...field,
        kind: "text" as const,
        label: null,
        defaultValue: "off",
        defaultSource: "application",
        minimum: null,
        maximum: null,
        choices: ["off", "on"],
        choiceLabels: {},
        help: null,
      })),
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
        choiceLabels: {},
        help: null,
      },
      ...(taskId === desktopTasks[1].taskId
        ? [
            {
              key: "reward",
              label: "奖励来源",
              flag: "--reward",
              kind: "text" as const,
              defaultValue: "033-seated-load-transfer",
              defaultSource: "method",
              minimum: null,
              maximum: null,
              choices: [
                "014-straight-crouch",
                "029-startup-phase",
                "032-middle-ankle",
                "033-seated-load-transfer",
              ],
              choiceLabels: {
                "014-straight-crouch": "014 · 蹲姿起步朝向保持",
                "029-startup-phase": "029 · 分阶段评分",
                "032-middle-ankle": "032 · 中位起身踝关节短程引导",
                "033-seated-load-transfer": "033 · 坐姿足底承重与起身衔接",
              },
              help: null,
            },
          ]
        : []),
    ],
  };
}
