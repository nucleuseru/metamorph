import assert from "node:assert/strict";
import { describe, test } from "node:test";

import {
  expandPreferredRegions,
  extractClientCountry,
  normalizeRegionList,
  parseRegionalTurnHosts,
  selectRegionalTurnHost,
} from "../src/lib/geo.ts";

describe("Geo-aware GPU placement and regional TURN helpers", () => {
  test("extractClientCountry reads trusted edge headers, rejects unknown codes, and ignores Accept-Language", () => {
    assert.equal(extractClientCountry(new Headers({ "cf-ipcountry": "de" })), "DE");
    assert.equal(extractClientCountry(new Headers({ "cloudfront-viewer-country": "US" })), "US");
    assert.equal(extractClientCountry(new Headers({ "x-vercel-ip-country": "sg" })), "SG");
    assert.equal(extractClientCountry(new Headers({ "fly-client-country": "NG" })), "NG");
    assert.equal(extractClientCountry(new Headers({ "x-appengine-country": "br" })), "BR");
    assert.equal(extractClientCountry(new Headers({ "x-client-country": "gb" })), "GB");

    // Unknown / Tor / invalid codes fall through to next valid header or undefined
    assert.equal(
      extractClientCountry(new Headers({ "cf-ipcountry": "XX", "x-vercel-ip-country": "FR" })),
      "FR",
    );
    assert.equal(extractClientCountry(new Headers({ "cf-ipcountry": "T1" })), undefined);
    assert.equal(extractClientCountry(new Headers({ "cf-ipcountry": "USA" })), undefined);

    // Deliberately ignores Accept-Language
    assert.equal(
      extractClientCountry(new Headers({ "accept-language": "en-US,en;q=0.9" })),
      undefined,
    );
  });

  test("expandPreferredRegions puts exact country first and expands latency-ordered GPU clusters", () => {
    const us = expandPreferredRegions("US");
    assert.deepEqual(us, ["US", "CA"]);

    const de = expandPreferredRegions("de");
    assert.equal(de[0], "DE");
    assert.ok(de.includes("NL"));
    assert.ok(de.includes("FR"));
    assert.ok(de.includes("GB"));

    // Africa maps to exact country first, then lowest-RTT Western/Southern EU cable hubs
    const ng = expandPreferredRegions("NG");
    assert.equal(ng[0], "NG");
    assert.deepEqual(ng.slice(1, 5), ["ES", "FR", "GB", "DE"]);

    const sg = expandPreferredRegions("SG");
    assert.equal(sg[0], "SG");
    assert.ok(sg.includes("JP"));
    assert.ok(sg.includes("AU"));

    assert.deepEqual(expandPreferredRegions("XX"), []);
    assert.deepEqual(normalizeRegionList(["de", "DE", "XX", "fr", "invalid"]), ["DE", "FR"]);
  });

  test("parseRegionalTurnHosts and selectRegionalTurnHost match exact country, macro-region, and Africa->EU fallback", () => {
    const hosts = parseRegionalTurnHosts(
      "eu=turn-eu.example.com, na=turn-us.example.com, apac=turn-ap.example.com, gb=turn-uk.example.com, invalid-entry",
    );
    assert.equal(hosts.size, 4);
    assert.equal(selectRegionalTurnHost(hosts, "GB"), "turn-uk.example.com");
    assert.equal(selectRegionalTurnHost(hosts, "DE"), "turn-eu.example.com");
    assert.equal(selectRegionalTurnHost(hosts, "US"), "turn-us.example.com");
    assert.equal(selectRegionalTurnHost(hosts, "CA"), "turn-us.example.com");
    assert.equal(selectRegionalTurnHost(hosts, "SG"), "turn-ap.example.com");
    assert.equal(selectRegionalTurnHost(hosts, "NG"), "turn-eu.example.com");
    assert.equal(selectRegionalTurnHost(hosts, "BR"), "turn-us.example.com");
    assert.equal(selectRegionalTurnHost(hosts, undefined), undefined);
    assert.equal(selectRegionalTurnHost(hosts, "XX"), undefined);
  });
});
