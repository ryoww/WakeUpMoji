export type ThemePreference = "system" | "light" | "dark";

const STORAGE_KEY = "wakeupmoji.theme";
const PREFERENCES: readonly string[] = ["system", "light", "dark"];

function isThemePreference(value: unknown): value is ThemePreference {
  return typeof value === "string" && PREFERENCES.includes(value);
}

// localStorage は WebView の設定次第で参照自体が例外になるため、失敗は既定値に落とす。
export function loadThemePreference(): ThemePreference {
  try {
    const stored = window.localStorage.getItem(STORAGE_KEY);
    return isThemePreference(stored) ? stored : "system";
  } catch {
    return "system";
  }
}

export function saveThemePreference(preference: ThemePreference): void {
  try {
    window.localStorage.setItem(STORAGE_KEY, preference);
  } catch {
    // 保存できない環境では、次回起動時に system へ戻る挙動で許容する。
  }
}

// data-theme が無いときだけ color-scheme が OS 設定に追従するため、system では属性を外す。
export function applyThemePreference(preference: ThemePreference): void {
  const root = document.documentElement;
  if (preference === "system") {
    root.removeAttribute("data-theme");
    return;
  }
  root.setAttribute("data-theme", preference);
}
