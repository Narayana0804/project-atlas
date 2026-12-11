/**
 * PROJECT ATLAS — Persistent Engineering Black Box Store (Level 2)
 *
 * Works seamlessly in BOTH:
 *   - Node.js CLI / validator (`npm run validate -- --level 2`), reading/writing
 *     `candidate/black-box/data.json` directly on disk.
 *   - Browser 3D dashboard (`npm run dev`), calling `/api/black-box` backed by the
 *     exact same `candidate/black-box/data.json` file.
 */

export const BLACK_BOX_STATUS = {
  implemented: true,
  storage: 'candidate/black-box/data.json',
  message: 'Persistent Shift Handover Black Box active (verified facts vs. outdated/false claims with citations).',
};

const isBrowser = typeof window !== 'undefined' && typeof fetch === 'function';

async function loadStore() {
  if (isBrowser) {
    const res = await fetch('/api/black-box');
    const json = await res.json();
    return json?.data || { schemaVersion: '1.0.0', entries: [], keyFiles: [], nextActions: [] };
  }
  const fs = await import('node:fs');
  const path = await import('node:path');
  const { fileURLToPath } = await import('node:url');
  const dir = path.dirname(fileURLToPath(import.meta.url));
  const dataPath = path.join(dir, 'data.json');
  const handoverPath = path.join(dir, 'handover.json');
  const targetPath = fs.existsSync(dataPath) ? dataPath : handoverPath;
  if (!fs.existsSync(targetPath)) {
    return { schemaVersion: '1.0.0', entries: [], keyFiles: [], nextActions: [] };
  }
  return JSON.parse(fs.readFileSync(targetPath, 'utf8'));
}

async function persistStore(store) {
  store.updatedAt = new Date().toISOString();
  if (isBrowser) {
    const res = await fetch('/api/black-box', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(store),
    });
    return res.ok;
  }
  const fs = await import('node:fs');
  const path = await import('node:path');
  const { fileURLToPath } = await import('node:url');
  const dir = path.dirname(fileURLToPath(import.meta.url));
  const dataPath = path.join(dir, 'data.json');
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(dataPath, `${JSON.stringify(store, null, 2)}\n`, 'utf8');
  return true;
}

/**
 * Save or update a contextual engineering record persistently on disk.
 * @param {object} entry
 */
export async function saveEntry(entry) {
  if (!entry || typeof entry !== 'object') {
    return { ok: false, implemented: true, message: 'Entry must be a non-null object.' };
  }
  const store = await loadStore();
  store.entries = Array.isArray(store.entries) ? store.entries : [];
  const id = entry.id || `NOTE-${String(store.entries.length + 1).padStart(2, '0')}`;
  const record = {
    id,
    status: entry.status || 'verified',
    category: entry.category || 'engineering_note',
    topic: entry.topic || 'Untitled Entry',
    summary: entry.summary || '',
    citations: Array.isArray(entry.citations) ? entry.citations : [],
    tags: Array.isArray(entry.tags) ? entry.tags : [],
  };
  const idx = store.entries.findIndex((e) => e.id === id);
  if (idx >= 0) store.entries[idx] = record;
  else store.entries.push(record);
  await persistStore(store);
  return { ok: true, implemented: true, entry: record, totalEntries: store.entries.length };
}

/**
 * List all persisted engineering context entries.
 */
export async function listEntries() {
  const store = await loadStore();
  const entries = Array.isArray(store.entries) ? store.entries : [];
  return {
    ok: true,
    implemented: true,
    storage: BLACK_BOX_STATUS.storage,
    updatedAt: store.updatedAt || null,
    entries,
  };
}

/**
 * Query relevant context entries by status, tag, or free-text keyword.
 * @param {{ status?: string, tag?: string, text?: string, category?: string }} [query]
 */
export async function queryEntries(query = {}) {
  const { entries } = await listEntries();
  const qText = (query.text || '').toLowerCase().trim();
  const qStatus = (query.status || '').toLowerCase().trim();
  const qCategory = (query.category || '').toLowerCase().trim();
  const qTag = (query.tag || '').toLowerCase().trim();

  const filtered = entries.filter((e) => {
    if (qStatus && String(e.status || '').toLowerCase() !== qStatus) return false;
    if (qCategory && String(e.category || '').toLowerCase() !== qCategory) return false;
    if (qTag && !(e.tags || []).some((t) => String(t).toLowerCase() === qTag)) return false;
    if (qText && !JSON.stringify(e).toLowerCase().includes(qText)) return false;
    return true;
  });

  return { ok: true, implemented: true, count: filtered.length, entries: filtered };
}

/**
 * Generate a concise shift-handover summary for a fresh engineering / AI agent session.
 */
export async function exportHandover() {
  const store = await loadStore();
  const entries = Array.isArray(store.entries) ? store.entries : [];
  const verifiedFacts = entries.filter((e) => e.status === 'verified');
  const outdatedOrFalseClaims = entries.filter((e) =>
    ['outdated', 'false', 'contradicted'].includes(String(e.status || '').toLowerCase())
  );

  const lines = [
    `=== ${store.workcell || 'ATLAS-6R'} SHIFT HANDOVER ===`,
    `Updated: ${store.updatedAt || 'N/A'} | Entries: ${entries.length} (${verifiedFacts.length} verified, ${outdatedOrFalseClaims.length} outdated/false)`,
    '',
    'VERIFIED FACTS:',
    ...verifiedFacts.map((e) => `  - [${e.id}] ${e.topic}: ${e.summary} (Citations: ${(e.citations || []).join('; ')})`),
    '',
    'OUTDATED / FALSE CLAIMS (DO NOT REPEAT):',
    ...outdatedOrFalseClaims.map((e) => `  - [${e.id} | ${String(e.status).toUpperCase()}] ${e.topic}: ${e.summary} (Citations: ${(e.citations || []).join('; ')})`),
    '',
    'NEXT ACTIONS:',
    ...(store.nextActions || []).map((a, i) => `  ${i + 1}. ${a}`),
  ];

  return {
    ok: true,
    implemented: true,
    workcell: store.workcell || 'ATLAS-6R',
    verifiedFacts,
    outdatedOrFalseClaims,
    keyFiles: store.keyFiles || [],
    nextActions: store.nextActions || [],
    summary: lines.join('\n'),
  };
}
