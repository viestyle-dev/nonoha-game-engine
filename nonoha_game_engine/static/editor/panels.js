// panels.js — the scene editor page's panels: the tree of entities, the fields of the selected entity, the edit/run
// switch. The DOM is built here; the keeper (nge-editor.js) stays without it.
//
// Each panel has a part without the DOM (what to show, what to send: treeRows, selectIds, undrawnIds, commonOf, fieldsOf,
// fieldsKey, readValue, nameChoices, setOps, nameOps, parentOps, destroyOps, childOps, freeName, nameOf, parentChoices, modeOps; the
// tests use these) and a part that builds the DOM from it (drawTree, drawFields, drawEntity, drawMode).
//
// - Many entities may be selected (Shift, Cmd or Ctrl on a row or in the view adds or takes off one: selectIds). The
//   fields show the types every selected entity has (commonOf), a field whose values differ is empty, and a change is
//   one set bundle with every selected ID. The entity panel then has the parent and destroy only (one name for many
//   entities would give siblings the same name; a child is made under one entity).
//
// - Fields come from the catalog's schema (one place): a field of shape [n] is n inputs, a field with `names` picks a
//   name of the resource table (catalog[names], the World's resource table as it is: the one list of those names, its
//   order their numbers; nameChoices); other fields are one input.
// - Values are not checked here. An input's text is sent as a number when it reads as one, else as it is; the World
//   checks it and the reply's `errors` are shown as they come (the keeper's 'errors').
// - Words: keys only (in the keeper's EDITOR_TEXT, the one table of the page's keys); the page passes `t(key, values)`.

/** The rows of the tree: [{ entity, depth, outside }] in the order shown. An entity is under its parent; one whose
 * parent is not in the list (left out of it) is at the top with `outside` (the parent's ID); a ring of parents is at
 * the top as well. */
export function treeRows(doc) {
  if (!doc) return [];
  const ids = new Set(doc.entities.map((e) => e.id));
  const kids = new Map();
  for (const e of doc.entities) if (e.parent != null && ids.has(e.parent)) (kids.get(e.parent) ?? kids.set(e.parent, []).get(e.parent)).push(e);
  const rows = [];
  const seen = new Set();
  const put = (e, depth, outside = null) => {
    if (seen.has(e.id)) return;
    seen.add(e.id);
    rows.push({ entity: e, depth, outside });
    for (const k of kids.get(e.id) ?? []) put(k, depth + 1);
  };
  for (const e of doc.entities) if (e.parent == null) put(e, 0);
  for (const e of doc.entities) if (e.parent != null && !ids.has(e.parent)) put(e, 0, e.parent);
  for (const e of doc.entities) put(e, 0); // a ring of parents
  return rows;
}

/** What the selection is after a press on `id` (null: beside every entity): with `add` (Shift, Cmd or Ctrl) the entity
 * is put in or taken out of `selected`, else it is the entity alone (nothing for a press beside every entity). One rule
 * for the tree and the view. */
export function selectIds(id, selected = [], add = false) {
  if (!add) return id == null ? [] : [id];
  if (id == null) return [...selected];
  return selected.includes(id) ? selected.filter((x) => x !== id) : [...selected, id];
}

/** The listed IDs the view does not draw: `drawn` is the IDs the view draws (its activities), null while no scene came
 * (then nothing is marked). The page knows what it draws; it does not need to know which types make an entity drawn. */
export function undrawnIds(inspect, drawn) {
  if (!inspect || drawn == null) return new Set();
  const have = drawn instanceof Set ? drawn : new Set(drawn);
  return new Set(inspect.entities.map((e) => e.id).filter((id) => !have.has(id)));
}

const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

/** What the fields panel shows for Inspect's selected: { ids, types: [[type, { values, mixed }]] }, the types every
 * selected entity has (in the order of the first), `values` the field values they share and `mixed` the fields whose
 * values differ (shown empty). One entity is the same with nothing mixed. */
export function commonOf(inspect) {
  const chosen = Object.entries(inspect?.selected ?? {});
  const ids = chosen.map(([id]) => Number(id));
  if (!chosen.length) return { ids, types: [] };
  const types = [];
  for (const [type, first] of Object.entries(chosen[0][1] ?? {})) {
    const all = chosen.map(([, v]) => v?.[type]);
    if (all.some((v) => v === undefined)) continue;
    const values = {};
    const mixed = [];
    for (const [field, value] of Object.entries(first ?? {})) {
      if (all.every((v) => same(v?.[field], value))) values[field] = value; else mixed.push(field);
    }
    types.push([type, { values, mixed }]);
  }
  return { ids, types };
}

/** The fields of one type of the schema: [{ field, count, names, options, int }]. `count` inputs (1 for a scalar, n for
 * shape [n]); `names` the resource table's key when the field takes a name, and `options` its names. */
export function fieldsOf(spec, catalog) {
  return Object.entries(spec?.fields ?? {}).map(([field, s]) => {
    const names = typeof s.names === 'string' ? s.names : null;
    const shape = Array.isArray(s.shape) ? s.shape : [];
    return {
      field,
      count: shape.reduce((a, b) => a * b, 1),
      shape,
      names,
      options: names ? (Array.isArray(catalog?.[names]) ? catalog[names] : []) : null,
      int: /int/.test(s.dtype ?? ''),
    };
  });
}

/** An input's text as it is sent: a number when it reads as one, else the text (the World refuses it, not the page). */
export function readValue(text) {
  const s = String(text).trim();
  const n = Number(s);
  return s !== '' && !Number.isNaN(n) ? n : text;
}

/** What the select of a field with `names` shows: { options: [{ value, label, disabled }], value }. The options are the
 * names of the resource table (f.options) in its order. The value is the name Inspect wrote; when the values of the
 * selected entities differ (`mixed`), or the value is not a name of the list (Inspect leaves a number that is not in
 * it as the number, or the list changed), a first option that cannot be picked says so (t('editor.mixed'),
 * t('editor.not-listed', { value })) and is the one shown: picking a name of the list writes it, nothing else does. */
export function nameChoices(f, value, mixed, t) {
  const options = (f.options ?? []).map((o) => ({ value: String(o), label: String(o), disabled: false }));
  if (mixed) return { options: [{ value: '', label: t('editor.mixed'), disabled: true }, ...options], value: '' };
  if (typeof value === 'string' && f.options.includes(value)) return { options, value };
  return { options: [{ value: '', label: t('editor.not-listed', { value: value == null ? '—' : String(value) }), disabled: true }, ...options], value: '' };
}

/** The value of a field from its inputs' texts: one value, or a list for a shape [n]. */
export function fieldValue(f, texts) {
  if (f.names) return texts[0];
  const vs = texts.map(readValue);
  return f.shape.length ? vs : vs[0];
}

/** The ops of one bundle that writes `value` to `field` of type `type` on the entities `ids`. */
export function setOps(ids, type, field, value) {
  return [{ op: 'set', ids: [...ids], type, values: { [field]: value } }];
}

/** The ops of one bundle that names the entities `ids` `name` (null takes the name off). */
export function nameOps(ids, name) {
  return [{ op: 'name', ids: [...ids], name }];
}

/** The ops of one bundle that puts the entities `ids` under `parent` (null: at the top). */
export function parentOps(ids, parent) {
  return [{ op: 'parent', ids: [...ids], parent }];
}

/** The ops of one bundle that destroys the entities `ids`. */
export function destroyOps(ids) {
  return [{ op: 'destroy', ids: [...ids] }];
}

/** The ops of one bundle that makes one entity under `parent` (null: at the top) named `name` (null: no name). The
 * entity is named by the ref `ref` inside the bundle (create has no name: the name op follows it); the reply's
 * `ids[ref]` is its ID. */
export function childOps(parent, name, ref = 'new') {
  const create = { op: 'create', ref, components: {} };
  if (parent != null) create.parent = parent;
  return name == null ? [create] : [create, ...nameOps([ref], name)];
}

/** The name an input's text gives: the text without spaces at its ends, null when nothing is left (no name). */
export function nameOf(text) {
  const s = String(text ?? '').trim();
  return s === '' ? null : s;
}

/** A name no listed child of `parent` (null: the top) has: `base`, else `base2`, `base3`, … (names on the way of a
 * name path are told apart, so two siblings are not given the same one). Only Inspect's list is known: a sibling
 * left out of it is not seen. */
export function freeName(inspect, parent, base = 'entity') {
  const taken = new Set((inspect?.entities ?? []).filter((e) => (e.parent ?? null) === (parent ?? null)).map((e) => e.name));
  if (!taken.has(base)) return base;
  let n = 2;
  while (taken.has(`${base}${n}`)) n++;
  return `${base}${n}`;
}

/** The parents the entity `id` (or the entities of a list of IDs) may be put under, from Inspect's list: [{ id, label }]
 * with the top first (id null), then the listed entities that are none of them nor under one (the World refuses a
 * loop, the list does not offer one). A parent left out of the list is offered as well (it is where it is). */
export function parentChoices(inspect, id, top = '—') {
  const mine = new Set(Array.isArray(id) ? id : [id]);
  const entities = inspect?.entities ?? [];
  const byId = new Map(entities.map((e) => [e.id, e]));
  const under = (e) => { for (const seen = new Set(); e && !seen.has(e.id); e = byId.get(e.parent)) { if (mine.has(e.id)) return true; seen.add(e.id); } return false; };
  const out = [{ id: null, label: top }];
  for (const e of entities) if (!under(e)) out.push({ id: e.id, label: `${e.name ?? '—'} #${e.id}` });
  for (const m of mine) {
    const parent = byId.get(m)?.parent;
    if (parent != null && !byId.has(parent) && !out.some((c) => c.id === parent)) out.push({ id: parent, label: `#${parent}` });
  }
  return out;
}

/** The ops of one bundle that switches the World to `mode` ('edit' or 'run'). */
export function modeOps(mode) {
  return [{ op: 'mode', mode }];
}

/** The mode the switch asks for: the other one of `running` (null when the state is not known yet). */
export function switchTo(running) {
  return running == null ? null : running ? 'edit' : 'run';
}

const el = (doc, tag, props = {}, kids = []) => {
  const n = doc.createElement(tag);
  for (const [k, v] of Object.entries(props)) if (k === 'class') n.className = v; else n[k] = v;
  n.append(...kids);
  return n;
};

/** Draw the tree into `ul`. pick(id, add) when a row is clicked (add: Shift, Cmd or Ctrl held). `undrawn`: the IDs the
 * view does not draw (undrawnIds), marked on their rows. */
export function drawTree(ul, inspect, { selected = [], undrawn = new Set(), pick, t }) {
  const d = ul.ownerDocument;
  ul.replaceChildren(...treeRows(inspect).map(({ entity: e, depth, outside }) => {
    const kids = [e.name ?? '—', el(d, 'span', { class: 'id', textContent: `#${e.id}` })];
    if (undrawn.has(e.id)) kids.push(el(d, 'span', { class: 'undrawn', textContent: '◌', title: t('editor.not-drawn') }));
    if (outside != null) kids.push(el(d, 'span', { class: 'id', textContent: t('editor.parent-outside', { parent: outside }) }));
    const li = el(d, 'li', { onclick: (ev) => pick(e.id, Boolean(ev.shiftKey || ev.metaKey || ev.ctrlKey)) }, kids);
    li.style.paddingLeft = `${depth * 14}px`;
    if (selected.includes(e.id) || String(e.id) in (inspect.selected ?? {})) li.className = 'sel';
    return li;
  }));
}

/** What decides whether the fields panel is built again: the selected IDs, the types they share and which fields of
 * them differ (commonOf), and for each type the schema's fields (their shape and the names they pick from). Values are
 * not in it: an inspect that only changes values gives the same key, and the panel only writes the values (not in an
 * input being typed in). */
export function fieldsKey(inspect, catalog) {
  const { ids, types } = commonOf(inspect);
  return JSON.stringify([ids, types.map(([type, { mixed }]) => {
    const spec = catalog?.schema?.[type];
    return [type, mixed, spec ? fieldsOf(spec, catalog).map((f) => [f.field, f.count, f.names, f.options]) : null];
  })]);
}

/** Whether a change of the inputs `texts` is sent: with many entities selected, not while an input is empty (a field
 * whose values differ shows empty inputs; a value is written to every entity only when it is whole). */
export function sendable(ids, texts) {
  return ids.length <= 1 || texts.every((x) => String(x).trim() !== '');
}

const shown = new WeakMap(); // box -> { key, put(inspect, active) }: what drawFields built there last

/** Draw the fields of the selected entities into `box`: the types they share (commonOf), the schema's fields with the
 * values Inspect sent (empty where they differ). send(ops) when an input is changed: one set bundle with every selected
 * ID. When fieldsKey is the same as last time the inputs are kept (what is being typed and where stays) and only the
 * values are written, but not into the focused input. */
export function drawFields(box, inspect, catalog, { send, t }) {
  const d = box.ownerDocument;
  const key = fieldsKey(inspect, catalog);
  const last = shown.get(box);
  if (last && last.key === key) { last.put(inspect, d.activeElement); return; }
  const { ids, types } = commonOf(inspect);
  if (!ids.length) {
    box.replaceChildren(el(d, 'p', { class: 'dim', textContent: t('editor.none-selected') }));
    shown.set(box, { key, put() {} });
    return;
  }
  const puts = []; // (doc, active) -> writes one part's value from a new inspect
  const head = el(d, 'h3');
  const title = (doc) => {
    if (ids.length > 1) { head.textContent = t('editor.selected-n', { n: ids.length, ids: ids.map((i) => `#${i}`).join(' ') }); return; }
    const e = (doc.entities ?? []).find((x) => x.id === ids[0]);
    head.textContent = `${e?.name ?? '—'} #${ids[0]}`;
  };
  title(inspect);
  puts.push(title);
  const parts = [head];
  for (const [type] of types) {
    const spec = catalog?.schema?.[type];
    const now = (doc) => commonOf(doc).types.find(([x]) => x === type)?.[1] ?? { values: {}, mixed: [] };
    const fs = el(d, 'fieldset', {}, [el(d, 'legend', { textContent: type })]);
    if (!spec) {
      const pre = el(d, 'pre');
      const write = (doc) => { const c = now(doc); pre.textContent = c.mixed.length ? '' : JSON.stringify(c.values); };
      write(inspect);
      puts.push(write);
      fs.append(pre);
      parts.push(fs);
      continue;
    }
    for (const f of fieldsOf(spec, catalog)) {
      const inputs = [];
      if (f.names) {
        inputs.push(el(d, 'select'));
      } else {
        for (let i = 0; i < f.count; i++) inputs.push(el(d, 'input', { type: 'text', inputMode: f.int ? 'numeric' : 'decimal' }));
      }
      const write = (doc, active) => {
        const c = now(doc);
        const v = c.values[f.field];
        const mixed = c.mixed.includes(f.field);
        for (const input of inputs) input.placeholder = mixed ? t('editor.mixed') : '';
        if (f.names) {
          const sel = inputs[0];
          if (sel === active) return;
          const c = nameChoices(f, v, mixed, t);
          sel.replaceChildren(...c.options.map((o) => el(d, 'option', { value: o.value, textContent: o.label, disabled: o.disabled })));
          sel.value = c.value;
          return;
        }
        const list = mixed ? [] : f.shape.length ? (Array.isArray(v) ? v.flat(Infinity) : []) : [v];
        inputs.forEach((input, i) => { if (input !== active) input.value = list[i] ?? ''; });
      };
      write(inspect, null);
      puts.push(write);
      const change = () => {
        const texts = inputs.map((i) => i.value);
        if (sendable(ids, texts)) send(setOps(ids, type, f.field, fieldValue(f, texts)));
      };
      for (const i of inputs) i.onchange = change;
      fs.append(el(d, 'label', { class: 'field' }, [el(d, 'span', { textContent: f.field }), el(d, 'span', { class: 'inputs' }, inputs)]));
    }
    parts.push(fs);
  }
  box.replaceChildren(...parts);
  shown.set(box, { key, put: (doc, active) => { for (const p of puts) p(doc, active); } });
}

const entityShown = new WeakMap(); // box -> { key, put(inspect, active) }: what drawEntity built there last

/** Draw the selected entity's name, parent, "make a child" and destroy into `box` (one entity selected: Inspect's
 * selected), the parent and destroy of all of them when many are, or "make one at the top" when none is. send(ops) with the bundle; made(reply) when a create was answered.
 * Like drawFields, the inputs stay while the entity and the parents offered are the same; the name is written again,
 * but not while it is being typed in. */
export function drawEntity(box, inspect, { send, t, made = () => {} }) {
  const d = box.ownerDocument;
  const ids = Object.keys(inspect?.selected ?? {}).map(Number);
  const id = ids.length === 1 ? ids[0] : null;
  const choices = ids.length ? parentChoices(inspect, ids, t('editor.entity.top')) : [];
  const key = JSON.stringify([inspect ? 1 : 0, ids, choices]);
  const last = entityShown.get(box);
  if (last && last.key === key) { last.put(inspect, d.activeElement); return; }
  const now = { doc: inspect }; // the last inspect (put keeps it): a new name is free in it
  const create = (parent) => send(childOps(parent, freeName(now.doc, parent))).then?.((r) => { if (r?.ok) made(r); });
  if (!inspect) { box.replaceChildren(); entityShown.set(box, { key, put() {} }); return; }
  if (!ids.length) {
    box.replaceChildren(el(d, 'div', { class: 'acts' }, [el(d, 'button', { textContent: t('editor.entity.create'), onclick: () => create(null) })]));
    entityShown.set(box, { key, put(doc) { now.doc = doc; } });
    return;
  }
  const entity = (doc, x) => (doc?.entities ?? []).find((e) => e.id === x);
  const name = el(d, 'input', { type: 'text', name: 'entity-name' });
  name.onchange = () => send(nameOps([id], nameOf(name.value)));
  const parent = el(d, 'select', { name: 'entity-parent' }, choices.map((c) => el(d, 'option', { value: c.id == null ? '' : String(c.id), textContent: c.label })));
  parent.onchange = () => send(parentOps(ids, parent.value === '' ? null : Number(parent.value)));
  const put = (doc, active) => {
    now.doc = doc;
    if (id != null && name !== active) name.value = entity(doc, id)?.name ?? '';
    if (parent === active) return;
    const parents = new Set(ids.map((x) => entity(doc, x)?.parent ?? null));
    if (parents.size === 1) { const [p] = parents; parent.value = p == null ? '' : String(p); } else parent.selectedIndex = -1; // they differ: empty
  };
  put(inspect, null);
  const parentRow = el(d, 'label', { class: 'field' }, [el(d, 'span', { textContent: t('editor.entity.parent') }), el(d, 'span', { class: 'inputs' }, [parent])]);
  const destroy = el(d, 'button', { textContent: t('editor.entity.destroy'), onclick: () => send(destroyOps(ids)) });
  box.replaceChildren(...(id == null
    ? [parentRow, el(d, 'div', { class: 'acts' }, [destroy])]
    : [
      el(d, 'label', { class: 'field' }, [el(d, 'span', { textContent: t('editor.entity.name') }), el(d, 'span', { class: 'inputs' }, [name])]),
      parentRow,
      el(d, 'div', { class: 'acts' }, [el(d, 'button', { textContent: t('editor.entity.create-child'), onclick: () => create(id) }), destroy]),
    ]));
  entityShown.set(box, { key, put });
}

/** Show the state on the tag and the switch's label; the switch is off while the state is not known. */
export function drawMode(tag, button, running, { t }) {
  tag.textContent = running == null ? '' : t(running ? 'editor.mode.run' : 'editor.mode.edit');
  tag.className = running ? 'tag run' : 'tag';
  const to = switchTo(running);
  button.disabled = to == null;
  button.textContent = to == null ? '' : t(to === 'run' ? 'editor.mode.to-run' : 'editor.mode.to-edit');
}
