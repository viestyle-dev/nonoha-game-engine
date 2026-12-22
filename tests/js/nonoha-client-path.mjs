// Where the plugin's tests and web/build.mjs read the nonoha client (an IIFE that sets `var NonohaClient`). The one place for it.
// Default: the copy kept in web/vendor/nonoha-client-js-1.2.0/ (dist/nonoha-client.iife.js of nonoha-client-js v1.2.0,
// Apache-2.0; see the README there). NONOHA_CLIENT_IIFE=<file> reads another build instead.
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
export const nonohaClientIife = process.env.NONOHA_CLIENT_IIFE
  ?? path.join(root, 'web/vendor/nonoha-client-js-1.2.0/nonoha-client.iife.js');
