import { Effect, Option } from "effect";
import { HttpServerRequest } from "effect/http";

import { toHeaders } from "./headers.ts";

/** Trusted CDN / edge proxy headers carrying 2-letter ISO-3166-1 alpha-2 country codes. */
const GEO_COUNTRY_HEADERS = [
  "cf-ipcountry",
  "cloudfront-viewer-country",
  "x-vercel-ip-country",
  "fly-client-country",
  "x-appengine-country",
  "x-client-country",
] as const;

const INVALID_COUNTRY_CODES = new Set(["XX", "T1", "ZZ"]);

type MacroRegion = "na" | "eu" | "af" | "me" | "apac" | "sa";

const NA_COUNTRIES = new Set(["US", "CA", "MX"]);
const EU_COUNTRIES = new Set([
  "GB",
  "DE",
  "NL",
  "FR",
  "ES",
  "IT",
  "PL",
  "SE",
  "NO",
  "FI",
  "DK",
  "BE",
  "CH",
  "AT",
  "IE",
  "PT",
  "CZ",
  "RO",
  "BG",
  "HU",
  "GR",
  "SK",
  "LT",
  "LV",
  "EE",
  "HR",
  "SI",
  "LU",
  "IS",
  "UA",
  "RS",
  "MD",
  "AL",
  "BA",
  "MK",
  "ME",
  "CY",
  "MT",
]);
const AF_COUNTRIES = new Set([
  "NG",
  "ZA",
  "KE",
  "GH",
  "EG",
  "MA",
  "TN",
  "DZ",
  "SN",
  "CI",
  "ET",
  "TZ",
  "UG",
  "CM",
  "RW",
  "AO",
  "MZ",
  "ZM",
  "ZW",
  "BW",
  "NA",
  "MU",
  "LY",
  "SD",
]);
const ME_COUNTRIES = new Set([
  "AE",
  "SA",
  "QA",
  "KW",
  "BH",
  "OM",
  "IL",
  "TR",
  "JO",
  "LB",
  "IQ",
  "EG",
]);
const APAC_COUNTRIES = new Set([
  "SG",
  "JP",
  "KR",
  "TW",
  "HK",
  "AU",
  "NZ",
  "IN",
  "ID",
  "MY",
  "TH",
  "VN",
  "PH",
  "CN",
  "PK",
  "BD",
  "LK",
  "NP",
]);
const SA_COUNTRIES = new Set([
  "BR",
  "AR",
  "CL",
  "CO",
  "PE",
  "UY",
  "EC",
  "VE",
  "BO",
  "PY",
  "CR",
  "PA",
  "DO",
  "PR",
  "GT",
  "HN",
  "SV",
  "NI",
  "JM",
  "TT",
]);

/** Vast.ai GPU markets ordered by lowest RTT from each macro-region. */
const MACRO_REGION_VAST_CLUSTERS: Readonly<Record<MacroRegion, ReadonlyArray<string>>> = {
  na: ["US", "CA"],
  eu: ["DE", "NL", "FR", "GB", "SE", "PL", "ES", "FI", "NO", "IT", "CZ", "CH", "BE", "AT", "IE"],
  // Subsea routes from Africa terminate primarily in Western/Southern Europe.
  af: ["ES", "FR", "GB", "DE", "NL", "IT", "PT"],
  me: ["AE", "IL", "TR", "DE", "NL", "FR", "GB", "IT"],
  apac: ["SG", "JP", "KR", "TW", "HK", "AU", "IN"],
  sa: ["BR", "CL", "CO", "US", "CA"],
};

const MACRO_REGION_TURN_FALLBACKS: Readonly<Record<MacroRegion, ReadonlyArray<string>>> = {
  na: ["na", "us", "ca"],
  eu: ["eu", "de", "nl", "gb", "fr"],
  af: ["af", "eu", "es", "fr", "gb", "de", "nl"],
  me: ["me", "eu", "ae", "de", "nl"],
  apac: ["apac", "ap", "sg", "jp", "au"],
  sa: ["sa", "br", "na", "us"],
};

/** Validates and normalizes a 2-letter uppercase ISO country code, rejecting unknown/reserved codes. */
export function normalizeCountryCode(raw: string | null | undefined): string | undefined {
  if (!raw) return undefined;
  const code = raw.trim().toUpperCase();
  if (!/^[A-Z]{2}$/.test(code) || INVALID_COUNTRY_CODES.has(code)) {
    return undefined;
  }
  return code;
}

/** Validates, normalizes, and deduplicates an array of 2-letter ISO country codes. */
export function normalizeRegionList(
  regions: ReadonlyArray<string> | undefined,
): ReadonlyArray<string> {
  if (!regions || regions.length === 0) return [];
  const seen = new Set<string>();
  const out: Array<string> = [];
  for (const raw of regions) {
    const code = normalizeCountryCode(raw);
    if (code && !seen.has(code)) {
      seen.add(code);
      out.push(code);
    }
  }
  return out;
}

/**
 * Extracts a client ISO-2 country code from trusted edge/proxy geolocation headers.
 * Deliberately ignores `Accept-Language` to avoid misplacing global English-browser users.
 */
export function extractClientCountry(headers: Headers): string | undefined {
  for (const headerName of GEO_COUNTRY_HEADERS) {
    const value = headers.get(headerName);
    const normalized = normalizeCountryCode(value);
    if (normalized) return normalized;
  }
  return undefined;
}

/** Maps a normalized ISO-2 country code to its macro-region cluster. */
export function countryToMacroRegion(countryCode: string): MacroRegion | undefined {
  const code = normalizeCountryCode(countryCode);
  if (!code) return undefined;
  if (NA_COUNTRIES.has(code)) return "na";
  if (EU_COUNTRIES.has(code)) return "eu";
  if (AF_COUNTRIES.has(code)) return "af";
  if (ME_COUNTRIES.has(code)) return "me";
  if (APAC_COUNTRIES.has(code)) return "apac";
  if (SA_COUNTRIES.has(code)) return "sa";
  return undefined;
}

/**
 * Expands a client ISO-2 country code into a deduplicated, latency-ordered list of
 * preferred Vast.ai country codes (exact country first, then nearest GPU hub cluster).
 */
export function expandPreferredRegions(countryCode: string): ReadonlyArray<string> {
  const code = normalizeCountryCode(countryCode);
  if (!code) return [];
  const macro = countryToMacroRegion(code);
  const cluster = macro ? MACRO_REGION_VAST_CLUSTERS[macro] : [];
  const seen = new Set<string>([code]);
  const out: Array<string> = [code];
  for (const candidate of cluster) {
    if (!seen.has(candidate)) {
      seen.add(candidate);
      out.push(candidate);
    }
  }
  return out;
}

/**
 * Parses a comma-separated regional TURN host map from `COTURN_REGIONAL_HOSTS`, e.g.:
 * `"eu=turn-eu.example.com,na=turn-us.example.com,apac=turn-ap.example.com"`.
 */
export function parseRegionalTurnHosts(raw: string | undefined): ReadonlyMap<string, string> {
  const map = new Map<string, string>();
  if (!raw) return map;
  for (const entry of raw.split(",")) {
    const trimmed = entry.trim();
    if (!trimmed) continue;
    const eqIdx = trimmed.indexOf("=");
    if (eqIdx <= 0) continue;
    const key = trimmed.slice(0, eqIdx).trim().toLowerCase();
    const host = trimmed.slice(eqIdx + 1).trim();
    if (key && host) {
      map.set(key, host);
    }
  }
  return map;
}

/**
 * Selects the closest configured TURN host for `countryCode`, checking exact ISO-2 code first,
 * then macro-region aliases (`na`, `eu`, `apac`, `sa`, `me`, `af` -> nearest EU fallback).
 */
export function selectRegionalTurnHost(
  regionalHosts: ReadonlyMap<string, string>,
  countryCode: string | undefined,
): string | undefined {
  if (regionalHosts.size === 0 || !countryCode) return undefined;
  const code = normalizeCountryCode(countryCode);
  if (!code) return undefined;

  const exact = regionalHosts.get(code.toLowerCase());
  if (exact) return exact;

  const macro = countryToMacroRegion(code);
  if (!macro) return undefined;
  for (const key of MACRO_REGION_TURN_FALLBACKS[macro]) {
    const match = regionalHosts.get(key);
    if (match) return match;
  }
  return undefined;
}

/** Reads the client's ISO-2 country code from the active Effect HTTP request if present. */
export const getClientCountryFromRequest: Effect.Effect<string | undefined> = Effect.map(
  Effect.serviceOption(HttpServerRequest.HttpServerRequest),
  (reqOpt) =>
    Option.isSome(reqOpt) ? extractClientCountry(toHeaders(reqOpt.value.headers)) : undefined,
);
