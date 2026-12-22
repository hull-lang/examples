const SUPERSCRIPT = "⁰¹²³⁴⁵⁶⁷⁸⁹";
const AU = 1.495978707e11;
const LIGHT_YEAR = 9.4607304725808e15;

/** Largest unit first. The first unit whose `from` fits the length wins. */
const UNITS = [
  { from: 0.95e9 * LIGHT_YEAR, size: 1e9 * LIGHT_YEAR, name: "Gly" },
  { from: 0.95e6 * LIGHT_YEAR, size: 1e6 * LIGHT_YEAR, name: "Mly" },
  { from: 0.095 * LIGHT_YEAR, size: LIGHT_YEAR, name: "ly" },
  { from: 0.095 * AU, size: AU, name: "AU" },
  { from: 1e3, size: 1e3, name: "km" },
  { from: 1, size: 1, name: "m" },
  { from: 1e-3, size: 1e-3, name: "mm" },
  { from: 1e-6, size: 1e-6, name: "µm" },
  { from: 1e-9, size: 1e-9, name: "nm" },
  { from: 0, size: 1e-12, name: "pm" },
] as const;

/** Upper bound of each realm in log10 metres. */
const REALMS = [
  { below: -10.25, name: "Carbon nucleus" },
  { below: -9.6, name: "Carbon atom" },
  { below: -6.5, name: "Diamond lattice" },
  { below: 5.5, name: "Everyday matter" },
  { below: 7.9, name: "Earth" },
  { below: 9.3, name: "Earth and Moon" },
  { below: 11.45, name: "The Sun" },
  { below: 12.45, name: "Saturn" },
  { below: 14.2, name: "Solar System" },
  { below: 18, name: "Interstellar space" },
  { below: 22, name: "Milky Way" },
  { below: 24.3, name: "Galaxy groups" },
  { below: 26.4, name: "Cosmic web" },
  { below: Infinity, name: "Observable universe · 93 Gly across" },
] as const;

export function powerOfTen(exponent: number): string {
  const digits = Array.from(String(Math.abs(exponent)), (d) => SUPERSCRIPT.charAt(Number(d))).join("");
  return `10${exponent < 0 ? "⁻" : ""}${digits}`;
}

function amount(value: number): string {
  if (value < 9.95) return value.toFixed(1);
  const step = 10 ** Math.max(0, Math.floor(Math.log10(value)) - 1);
  return (Math.round(value / step) * step).toLocaleString("en-US");
}

/** `-11` -> `10⁻¹¹ m · 10 pm` */
export function formatScale(logM: number): string {
  const metres = 10 ** logM;
  const unit = UNITS.find((u) => metres >= u.from);
  const text = unit ? `${amount(metres / unit.size)} ${unit.name}` : "";
  return `${powerOfTen(Math.round(logM))} m · ${text}`;
}

export function realmName(logM: number): string {
  return REALMS.find((r) => logM < r.below)?.name ?? "";
}
