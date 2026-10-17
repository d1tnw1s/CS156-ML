"""Writes debug/review.html, a page for checking predictions and turning them into labels.

Crops are grouped by the rendered condition's prediction. Inside a group, wrong ones stand
out because they look different from their neighbors. Click a wrong crop and pick the right
class from its top 5, or search every class by English or Korean name. Mark each group
reviewed when it looks right. "Download labels.csv" saves everything; move that file to
data/labels.csv for evaluate.py. Progress is kept in the browser, so you can close the tab.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path


def parse_extra(text: str) -> dict:
    """The manifest's extra column (JSON) as a dict, empty when missing or broken."""
    try:
        value = json.loads(text or "{}")
        return value if isinstance(value, dict) else {}
    except json.JSONDecodeError:
        return {}


def parse_members(text: str) -> list[dict]:
    """A class's members column (JSON) as a list, empty when missing or broken."""
    try:
        value = json.loads(text or "[]")
        return value if isinstance(value, list) else []
    except json.JSONDecodeError:
        return []


def write(dest: Path, preds: list[dict], classes: list[dict], index: list[dict],
          crops_dir: Path, refs_dir: Path) -> None:
    """Write the labeling page. It links crops and icons by relative path, so keep the folders in place."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    rel_crops = os.path.relpath(crops_dir, dest.parent).replace(os.sep, "/")
    rel_refs = os.path.relpath(refs_dir, dest.parent).replace(os.sep, "/")

    by_crop = {}
    for p in preds:
        by_crop.setdefault(p["crop_file"], {})[p["condition"]] = p
    crops = []
    for crop_file, conds in by_crop.items():
        r = conds.get("rendered") or conds.get("naive")
        crops.append({"id": crop_file, "type": r["slot_type"], "img": f"{rel_crops}/{crop_file}",
                      "game": r["game_id"], "team": r["team"], "row": r["row"], "me": r["is_me"],
                      "frame": r["frame_color"], "pred": r["pred_class"], "ratio": float(r["ratio"]),
                      "d1": float(r["d1"]), "top": r["top5"].split("|"),
                      "naive": conds.get("naive", {}).get("pred_class", "")})
    cls = {}
    for c in classes:
        members = parse_members(c.get("members", ""))
        cls[c["class_id"]] = {"kind": c["kind"], "name": c["name_en"], "ko": c["name_ko"],
                              "rarity": c["rarity"], "img": f"{rel_refs}/{c['ref_files'].split('|')[0]}",
                              "names": list(dict.fromkeys(m["name"] for m in members if m.get("name")))
                              if c["kind"] == "augment" else []}
    data = {"generated": datetime.now().isoformat(timespec="minutes"), "crops": crops, "classes": cls,
            "storage_key": "mayhem-review-v2"}
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    dest.write_text(TEMPLATE.replace("__DATA__", payload), encoding="utf-8")


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Mayhem Reader review</title>
<style>
:root { --bg:#121419; --panel:#1b1e25; --panel2:#232733; --text:#ebe8e2; --muted:#9aa1ad;
        --line:#2d3240; --ok:#3fb27f; --bad:#e5534b; --warn:#e3a33b; --fix:#6aa7ff; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--text);
       font:14px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", "Apple SD Gothic Neo", sans-serif; }
header { position:sticky; top:0; z-index:10; background:rgba(18,20,25,.97); border-bottom:1px solid var(--line);
         padding:10px 16px; display:flex; flex-wrap:wrap; gap:10px 16px; align-items:center; }
h1 { font-size:15px; margin:0 8px 0 0; font-weight:600; }
.tabs { display:flex; gap:6px; flex-wrap:wrap; }
button { font:inherit; color:var(--text); background:var(--panel2); border:1px solid var(--line);
         border-radius:6px; padding:5px 10px; cursor:pointer; }
button:hover { border-color:#4a5163; }
button.on { background:#33405a; border-color:#5a76a8; }
button.primary { background:#2f6f53; border-color:#3fb27f; }
.stat { color:var(--muted); font-size:13px; }
.help { color:var(--muted); font-size:13px; margin:10px 16px 0; max-width:900px; }
.legend span { display:inline-block; margin-right:14px; }
.sw { display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:5px; vertical-align:-1px; }
main { padding-bottom:80px; }
.group { background:var(--panel); border:1px solid var(--line); border-radius:8px; margin:12px 16px; padding:10px 12px; }
.group.done { border-color:#2f6f53; }
.group.done .tiles { opacity:.55; }
.ghead { display:flex; align-items:center; gap:12px; flex-wrap:wrap; }
.ghead img { width:56px; height:56px; border-radius:6px; background:#000; }
.gname { font-weight:600; }
.gsub { color:var(--muted); font-size:12px; }
.ghead .spacer { flex:1; }
.tiles { display:flex; flex-wrap:wrap; gap:6px; margin-top:10px; }
.tile { position:relative; border:2px solid transparent; border-radius:6px; padding:2px; cursor:pointer; background:#0d0f13; }
.tile img { display:block; image-rendering:pixelated; }
.tile.wrong { border-color:var(--bad); }
.tile.fixed { border-color:var(--fix); }
.tile.unknown { border-color:var(--warn); }
.tile .dot { position:absolute; top:3px; right:3px; width:8px; height:8px; border-radius:50%; background:var(--warn); }
.tile .tag { position:absolute; left:0; right:0; bottom:-1px; font-size:10px; line-height:12px; text-align:center;
             background:rgba(0,0,0,.75); color:#cfe0ff; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
#picker { position:fixed; inset:0; background:rgba(0,0,0,.6); display:none; z-index:20; }
#picker .box { position:absolute; left:50%; top:6vh; transform:translateX(-50%); width:min(760px, 94vw);
               max-height:88vh; overflow:auto; background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:14px; }
.prow { display:flex; gap:14px; align-items:center; margin-bottom:10px; }
.prow img.big { image-rendering:pixelated; border-radius:6px; background:#000; }
.cands { display:flex; flex-wrap:wrap; gap:8px; }
.cand { width:118px; text-align:center; border:1px solid var(--line); border-radius:8px; padding:6px; cursor:pointer; background:var(--panel2); }
.cand:hover { border-color:var(--fix); }
.cand img { width:56px; height:56px; border-radius:6px; background:#000; }
.cand .n { font-size:11px; line-height:1.25; margin-top:4px; word-break:break-word; }
.cand .r { font-size:10px; color:var(--muted); }
input[type=search] { width:100%; padding:7px 9px; border-radius:6px; border:1px solid var(--line); background:#101217; color:var(--text); font:inherit; margin:10px 0; }
.empty { color:var(--muted); margin:20px 16px; }
</style>
</head>
<body>
<header>
  <h1>Mayhem Reader review</h1>
  <div class="tabs" id="tabs"></div>
  <span class="stat" id="stat"></span>
  <span style="flex:1"></span>
  <button id="onlyOpen">Hide reviewed groups</button>
  <button class="primary" id="download">Download labels.csv</button>
  <button id="reset">Reset</button>
</header>
<p class="help">Each group is one predicted class. The big icon is Riot's art, the small ones are your crops,
least confident first. Click any crop that doesn't belong and pick the right class. When a group looks right,
press <b>Looks right</b>. Only reviewed groups count as labels.</p>
<p class="help">Augments: you're checking the <b>picture</b>, not the name. Riot reuses one picture for several
augments, so each augment group lists every augment that uses its picture. Ignore the tint, the frame and the
faint pattern colors. Same shape and same background pattern means it belongs.</p>
<p class="help legend"><span><i class="sw" style="background:var(--warn)"></i>dot = unsure (close second choice, or a weak match)</span>
<span><i class="sw" style="background:var(--bad)"></i>marked wrong, needs a class</span>
<span><i class="sw" style="background:var(--fix)"></i>corrected</span>
<span><i class="sw" style="background:var(--warn)"></i>outline = not in the reference set</span></p>
<main id="main"></main>
<div id="picker"><div class="box" id="pbox"></div></div>
<script id="data" type="application/json">__DATA__</script>
<script>
(function () {
  const DATA = JSON.parse(document.getElementById('data').textContent);
  const TYPES = ['champion', 'spell', 'augment', 'item'];
  const ZOOM = { champion: 1, spell: 2, augment: 1.5, item: 1.5 };
  const SIZE = { champion: 65, spell: 26, augment: 48, item: 46 };
  const byId = {}; DATA.crops.forEach(c => byId[c.id] = c);
  let state = { labels: {}, done: {} };
  try {
    let s = localStorage.getItem(DATA.storage_key);
    if (!s) {  // carry over progress from an older version of this page
      let best = null, bestSize = -1;
      for (let i = 0; i < localStorage.length; i++) {
        const k = localStorage.key(i);
        if (!k || !k.startsWith('mayhem-review') || k === DATA.storage_key) continue;
        const v = JSON.parse(localStorage.getItem(k) || '{}');
        const size = Object.keys(v.labels || {}).length + Object.keys(v.done || {}).length;
        if (size > bestSize) { best = v; bestSize = size; }
      }
      if (best) s = JSON.stringify(best);
    }
    if (s) state = JSON.parse(s);
  } catch (e) {}
  state.labels = state.labels || {}; state.done = state.done || {};
  // drop labels that point at classes this page no longer has (augments were regrouped)
  Object.keys(state.labels).forEach(id => {
    const l = state.labels[id];
    if (!byId[id] || (l.status === 'corrected' && !DATA.classes[l.cls])) delete state.labels[id];
  });
  const unsureCrop = c => c.ratio > 0.8 || c.d1 > 0.3;
  let current = TYPES.find(t => DATA.crops.some(c => c.type === t)) || 'champion';
  let hideDone = false;

  function save() { try { localStorage.setItem(DATA.storage_key, JSON.stringify(state)); } catch (e) {} }
  function cls(id) { return DATA.classes[id] || { name: id, ko: '', img: '', rarity: '' }; }
  function gkey(t, pred) { return t + '|' + pred; }
  function el(tag, attrs, kids) {
    const n = document.createElement(tag);
    for (const k in (attrs || {})) {
      if (k === 'text') n.textContent = attrs[k]; else if (k === 'cls') n.className = attrs[k];
      else if (k.startsWith('on')) n.addEventListener(k.slice(2), attrs[k]); else n.setAttribute(k, attrs[k]);
    }
    (kids || []).forEach(k => k && n.appendChild(k));
    return n;
  }

  function stats() {
    const crops = DATA.crops.filter(c => c.type === current);
    let reviewed = 0, fixed = 0, open = 0;
    crops.forEach(c => {
      const l = state.labels[c.id];
      if (l && l.status === 'wrong') open++;
      if (l && (l.status === 'corrected' || l.status === 'unknown')) fixed++;
      if (state.done[gkey(c.type, c.pred)] && !(l && l.status === 'wrong')) reviewed++;
    });
    document.getElementById('stat').textContent =
      `${current}: ${reviewed}/${crops.length} reviewed, ${fixed} corrected` + (open ? `, ${open} still need a class` : '');
  }

  function tabs() {
    const box = document.getElementById('tabs'); box.innerHTML = '';
    TYPES.forEach(t => {
      const n = DATA.crops.filter(c => c.type === t).length;
      if (!n) return;
      box.appendChild(el('button', { cls: t === current ? 'on' : '', text: `${t} (${n})`,
        onclick: () => { current = t; render(); window.scrollTo(0, 0); } }));
    });
  }

  function tile(c) {
    const l = state.labels[c.id];
    const z = ZOOM[c.type], s = Math.round(SIZE[c.type] * z);
    const t = el('div', { cls: 'tile' + (l ? ' ' + ({ wrong: 'wrong', corrected: 'fixed', unknown: 'unknown' })[l.status] : ''),
      title: `${c.game} team ${c.team} row ${c.row}${c.me === '1' ? ' (you)' : ''} | ratio ${c.ratio.toFixed(2)}` +
             (c.naive && c.naive !== c.pred ? ` | naive guessed ${cls(c.naive).name}` : '') });
    t.appendChild(el('img', { src: c.img, width: s, height: s, loading: 'lazy', alt: '' }));
    if (unsureCrop(c)) t.appendChild(el('span', { cls: 'dot' }));
    if (l && l.status === 'corrected') t.appendChild(el('span', { cls: 'tag', text: cls(l.cls).name }));
    if (l && l.status === 'unknown') t.appendChild(el('span', { cls: 'tag', text: 'not listed' }));
    t.addEventListener('click', () => {
      if (l) { delete state.labels[c.id]; save(); render(); return; }
      state.labels[c.id] = { status: 'wrong' }; save(); render(); openPicker(c);
    });
    return t;
  }

  function render() {
    tabs();
    const main = document.getElementById('main'); main.innerHTML = '';
    const crops = DATA.crops.filter(c => c.type === current);
    const groups = {};
    crops.forEach(c => (groups[c.pred] = groups[c.pred] || []).push(c));
    const keys = Object.keys(groups).sort((a, b) => groups[b].length - groups[a].length || cls(a).name.localeCompare(cls(b).name));
    let shown = 0;
    keys.forEach(k => {
      const done = !!state.done[gkey(current, k)];
      if (hideDone && done) return;
      shown++;
      const members = groups[k].slice().sort((a, b) => b.ratio - a.ratio);
      const info = cls(k);
      const unsure = members.filter(unsureCrop).length;
      const g = el('section', { cls: 'group' + (done ? ' done' : '') });
      const shared = (info.names || []).length > 1
        ? el('div', { cls: 'gsub', title: info.names.join(', '),
            text: `Same picture as ${info.names.length} augments: ` + info.names.slice(0, 6).join(', ') + (info.names.length > 6 ? ', …' : '') })
        : null;
      const head = el('div', { cls: 'ghead' }, [
        el('img', { src: info.img, alt: '' }),
        el('div', {}, [el('div', { cls: 'gname', text: info.name }),
          el('div', { cls: 'gsub', text: [info.ko, info.rarity, `${members.length} crops`, unsure ? `${unsure} unsure` : ''].filter(Boolean).join(' · ') }),
          shared]),
        el('span', { cls: 'spacer' }),
        el('button', { cls: done ? 'on' : '', text: done ? 'Reviewed ✓' : 'Looks right',
          onclick: () => { if (done) delete state.done[gkey(current, k)]; else state.done[gkey(current, k)] = 1; save(); render(); } })
      ]);
      g.appendChild(head);
      const tiles = el('div', { cls: 'tiles' }); members.forEach(c => tiles.appendChild(tile(c)));
      g.appendChild(tiles); main.appendChild(g);
    });
    if (!shown) main.appendChild(el('p', { cls: 'empty', text: 'Every group on this tab is reviewed.' }));
    stats();
  }

  function choose(c, status, id) {
    state.labels[c.id] = status === 'unknown' ? { status: 'unknown' } : { status: 'corrected', cls: id };
    save(); closePicker(); render();
  }

  function candCard(c, id, note) {
    const info = cls(id);
    return el('div', { cls: 'cand', onclick: () => id === c.pred ? (delete state.labels[c.id], save(), closePicker(), render()) : choose(c, 'corrected', id) }, [
      el('img', { src: info.img, alt: '' }), el('div', { cls: 'n', text: info.name }),
      el('div', { cls: 'r', text: [info.ko, note].filter(Boolean).join(' · ') })]);
  }

  function openPicker(c) {
    const box = document.getElementById('pbox'); box.innerHTML = '';
    const s = Math.round(SIZE[c.type] * 3);
    box.appendChild(el('div', { cls: 'prow' }, [
      el('img', { cls: 'big', src: c.img, width: s, height: s, alt: '' }),
      el('div', {}, [el('div', { cls: 'gname', text: 'What is this?' }),
        el('div', { cls: 'gsub', text: `${c.game}, team ${c.team}, row ${c.row}${c.frame ? ', ' + c.frame + ' frame' : ''}` }),
        el('div', { cls: 'gsub', text: 'Pick the matching icon. The first card is the current guess.' })])]));
    const cands = el('div', { cls: 'cands' });
    c.top.forEach((id, i) => cands.appendChild(candCard(c, id, i === 0 ? 'current guess' : `#${i + 1}`)));
    box.appendChild(cands);
    const search = el('input', { type: 'search', placeholder: 'Not there? Search every ' + c.type + ' by English or Korean name' });
    const results = el('div', { cls: 'cands' });
    const matches = (id, q) => {
      const k = DATA.classes[id];
      return [k.name, k.ko].concat(k.names || []).some(s => (s || '').toLowerCase().includes(q));
    };
    search.addEventListener('input', () => {
      const q = search.value.trim().toLowerCase(); results.innerHTML = '';
      if (q.length < 2) return;
      Object.keys(DATA.classes).filter(id => DATA.classes[id].kind === c.type && matches(id, q))
        .slice(0, 40).forEach(id => results.appendChild(candCard(c, id, '')));
    });
    box.appendChild(search); box.appendChild(results);
    box.appendChild(el('div', { cls: 'prow' }, [
      el('button', { text: 'Show every ' + c.type + ' picture', onclick: () => {
        results.innerHTML = ''; search.value = '';
        Object.keys(DATA.classes).filter(id => DATA.classes[id].kind === c.type)
          .forEach(id => results.appendChild(candCard(c, id, ''))); } }),
      el('button', { text: 'Not in the reference set', onclick: () => choose(c, 'unknown') }),
      el('button', { text: 'Cancel', onclick: () => { closePicker(); render(); } })]));
    document.getElementById('picker').style.display = 'block';
    setTimeout(() => search.focus(), 30);
  }
  function closePicker() { document.getElementById('picker').style.display = 'none'; }
  document.getElementById('picker').addEventListener('click', e => { if (e.target.id === 'picker') { closePicker(); render(); } });
  document.addEventListener('keydown', e => { if (e.key === 'Escape') { closePicker(); render(); } });

  function csvCell(v) { v = String(v == null ? '' : v); return /[",\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v; }
  document.getElementById('download').addEventListener('click', () => {
    const rows = [['crop_file', 'slot_type', 'label_class', 'label_name', 'status', 'reviewed']];
    DATA.crops.forEach(c => {
      const l = state.labels[c.id];
      const reviewed = state.done[gkey(c.type, c.pred)] ? 1 : 0;
      let label = c.pred, status = 'accepted';
      if (l && l.status === 'corrected') { label = l.cls; status = 'corrected'; }
      else if (l && l.status === 'unknown') { label = 'unknown'; status = 'unknown'; }
      else if (l && l.status === 'wrong') { label = ''; status = 'needs_class'; }
      const isReviewed = (status === 'corrected' || status === 'unknown') ? 1 : (status === 'accepted' ? reviewed : 0);
      rows.push([c.id, c.type, label, label === 'unknown' ? 'not listed' : (label ? cls(label).name : ''), status, isReviewed]);
    });
    const blob = new Blob([rows.map(r => r.map(csvCell).join(',')).join('\n') + '\n'], { type: 'text/csv' });
    const a = el('a', { href: URL.createObjectURL(blob), download: 'labels.csv' });
    document.body.appendChild(a); a.click(); a.remove();
  });
  document.getElementById('reset').addEventListener('click', () => {
    if (confirm('Clear every mark and review on this page?')) { state = { labels: {}, done: {} }; save(); render(); }
  });
  document.getElementById('onlyOpen').addEventListener('click', e => {
    hideDone = !hideDone; e.target.textContent = hideDone ? 'Show reviewed groups' : 'Hide reviewed groups'; render();
  });
  render();
})();
</script>
</body>
</html>
"""
