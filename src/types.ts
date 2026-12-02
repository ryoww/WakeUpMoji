export type LocalModel = {
  name: string;
  path: string;
  kind: string;
};

export type CatalogModel = {
  label: string;
  repoId: string;
  note: string;
};

export type PythonEvent = {
  type: string;
  message?: string;
  value?: number;
  fileName?: string;
  paths?: string[];
  path?: string;
  outputs?: string[];
  silent?: string[];
  models?: LocalModel[];
  roots?: string[];
  catalog?: CatalogModel[];
  qwenRuntime?: string | null;
};

export type ModelState = {
  models: LocalModel[];
  roots: string[];
  catalog: CatalogModel[];
  qwenRuntime: string | null;
};

export type TranscriptionRequest = {
  inputs: string[];
  modelPath: string;
  language: string | null;
  outputFormat: string;
  outputDir: string | null;
  device: string;
  enhanceSpeech: boolean;
  overwrite: boolean;
};
