(() => {
  if (!document.body) return null;
  const MAX_DEPTH = 16;
  const cache = window.__jevFast ||= {ids: new WeakMap(), nodes: new Map(), meta: new WeakMap(), next: 1};
  if (!cache.meta) cache.meta = new WeakMap();

  const identity = e => {
    if (!cache.ids.has(e)) cache.ids.set(e, cache.next++);
    const id = cache.ids.get(e);
    cache.nodes.set(id, e);
    return id;
  };
  for (const [id, e] of cache.nodes) if (!e || !e.isConnected) cache.nodes.delete(id);

  const safe = e => !['password', 'file', 'hidden'].includes(e.type);

  const matchesSel = (e, sel) => {
    try {
      return !!(e && typeof e.matches === 'function' && e.matches(sel));
    } catch (_) {
      return false;
    }
  };

  // Walk up across open ShadowRoot hosts AND same-origin iframe elements.
  const parentAcross = node => {
    if (!node) return null;
    if (node.parentElement) return node.parentElement;
    const root = typeof node.getRootNode === 'function' ? node.getRootNode() : null;
    if (root && root !== node && root.host) return root.host;
    return null;
  };

  const closestAcross = (e, sel) => {
    let cur = e;
    let steps = 0;
    while (cur && steps++ < 128) {
      if (matchesSel(cur, sel)) return cur;
      cur = parentAcross(cur);
    }
    return null;
  };

  const getComputed = e => {
    try {
      const win = (e.ownerDocument && e.ownerDocument.defaultView) || window;
      return typeof win.getComputedStyle === 'function' ? win.getComputedStyle(e) : null;
    } catch (_) {
      return null;
    }
  };

  const visible = e => {
    if (!e || !e.isConnected) return false;
    if (closestAcross(e, '[aria-hidden="true"],[inert]')) return false;
    if (typeof e.checkVisibility === 'function') {
      return e.checkVisibility({checkOpacity: true, checkVisibilityCSS: true});
    }
    const cs = getComputed(e);
    if (cs) {
      if (cs.display === 'none' || cs.visibility === 'hidden' || cs.visibility === 'collapse') return false;
      if (cs.opacity !== undefined && parseFloat(cs.opacity) <= 0.01) return false;
    }
    const r = typeof e.getBoundingClientRect === 'function' ? e.getBoundingClientRect() : null;
    if (r) return r.width > 0 && r.height > 0;
    return e.offsetWidth > 0 || e.offsetHeight > 0;
  };

  const lookupById = (e, id) => {
    if (!id) return null;
    const root = typeof e.getRootNode === 'function' ? e.getRootNode() : null;
    if (root && typeof root.getElementById === 'function') {
      const found = root.getElementById(id);
      if (found) return found;
    }
    const doc = e.ownerDocument || document;
    return doc && typeof doc.getElementById === 'function' ? doc.getElementById(id) : null;
  };

  const name = (e, seen = new Set()) => {
    if (!e || seen.has(e)) return '';
    seen.add(e);
    const referenced = (e.getAttribute('aria-labelledby') || '').split(/\s+/)
      .map(id => name(lookupById(e, id), seen)).filter(Boolean).join(' ');
    const childText = e.tagName === 'INPUT' ? '' :
      [...(e.childNodes || [])].map(n => n.nodeType === 3 ? n.textContent :
        n.nodeType === 1 && n.getAttribute('aria-hidden') !== 'true' ? name(n, seen) : '').join(' ').trim();
    const shadowText = (!childText && e.shadowRoot && e.tagName !== 'INPUT')
      ? [...(e.shadowRoot.childNodes || [])].map(n => n.nodeType === 3 ? n.textContent :
          n.nodeType === 1 && n.getAttribute('aria-hidden') !== 'true' ? name(n, seen) : '').join(' ').trim()
      : '';
    return referenced || e.getAttribute('aria-label') ||
      [...(e.labels || [])].map(l => name(l, seen)).filter(Boolean).join(' ') ||
      (['button', 'submit', 'reset'].includes(e.type) ? e.value : '') || e.getAttribute('alt') ||
      childText || shadowText ||
      e.getAttribute('title') || e.getAttribute('placeholder') || '';
  };

  const roles = ['button', 'link', 'checkbox', 'radio', 'switch', 'tab', 'menuitem', 'menuitemradio',
    'option', 'gridcell', 'combobox', 'textbox', 'searchbox', 'spinbutton'];
  const selector = 'a[href],button,input,textarea,select,summary,[contenteditable="true"],' +
    roles.map(r => '[role="' + r + '"]').join(',');

  const role = e => {
    const explicit = e.getAttribute('role');
    if (roles.includes(explicit)) return explicit;
    if (e.tagName === 'BUTTON' || e.tagName === 'SUMMARY') return 'button';
    if (e.tagName === 'A') return 'link';
    if (e.tagName === 'SELECT') return 'combobox';
    if (e.tagName === 'TEXTAREA' || e.isContentEditable) return 'textbox';
    if (e.tagName === 'INPUT') {
      if (['checkbox', 'radio'].includes(e.type)) return e.type;
      if (['button', 'submit', 'reset', 'image'].includes(e.type)) return 'button';
      if (e.type === 'search') return 'searchbox';
      if (e.type === 'number') return 'spinbutton';
      if (['text', 'email', 'url', 'tel'].includes(e.type)) return 'textbox';
    }
    return null;
  };

  const intersectRect = (a, b) => {
    const left = Math.max(a.left, b.left);
    const top = Math.max(a.top, b.top);
    const right = Math.min(a.right, b.right);
    const bottom = Math.min(a.bottom, b.bottom);
    return {left, top, right, bottom, w: Math.max(0, right - left), h: Math.max(0, bottom - top)};
  };

  const rectFromBox = (x, y, w, h) => ({left: x, top: y, right: x + w, bottom: y + h, w: Math.max(0, w), h: Math.max(0, h)});

  const iframeContentBox = iframe => {
    const r = iframe.getBoundingClientRect();
    const cs = getComputed(iframe);
    const bl = cs ? (parseFloat(cs.borderLeftWidth) || 0) : 0;
    const bt = cs ? (parseFloat(cs.borderTopWidth) || 0) : 0;
    const br = cs ? (parseFloat(cs.borderRightWidth) || 0) : 0;
    const bb = cs ? (parseFloat(cs.borderBottomWidth) || 0) : 0;
    const pl = cs ? (parseFloat(cs.paddingLeft) || 0) : 0;
    const pt = cs ? (parseFloat(cs.paddingTop) || 0) : 0;
    const pr = cs ? (parseFloat(cs.paddingRight) || 0) : 0;
    const pb = cs ? (parseFloat(cs.paddingBottom) || 0) : 0;
    const x = r.x + bl + pl;
    const y = r.y + bt + pt;
    const w = Math.max(0, r.width - bl - br - pl - pr);
    const h = Math.max(0, r.height - bt - bb - pt - pb);
    return {x, y, w, h};
  };

  // Recompute fresh accumulated iframe offset + clip for any connected element.
  const frameGeometry = e => {
    const meta = cache.meta.get(e);
    if (!meta || !meta.frames || !meta.frames.length) {
      return {
        offsetX: 0,
        offsetY: 0,
        clip: rectFromBox(0, 0, innerWidth, innerHeight),
        doc: (e && e.ownerDocument) || document,
      };
    }
    let ox = 0, oy = 0;
    let clip = rectFromBox(0, 0, innerWidth, innerHeight);
    for (const fr of meta.frames) {
      if (!fr || !fr.isConnected) return null;
      const box = iframeContentBox(fr);
      const absBox = rectFromBox(ox + box.x, oy + box.y, box.w, box.h);
      clip = intersectRect(clip, absBox);
      ox += box.x;
      oy += box.y;
    }
    return {offsetX: ox, offsetY: oy, clip, doc: meta.doc || (e && e.ownerDocument) || document};
  };

  // Pierce open Shadow DOM roots from a document/root at local coordinates (lx, ly).
  const deepElementFromPoint = (root, lx, ly) => {
    if (!root || typeof root.elementFromPoint !== 'function') return null;
    let hit = root.elementFromPoint(lx, ly);
    let depth = 0;
    while (hit && hit.shadowRoot && typeof hit.shadowRoot.elementFromPoint === 'function' && depth++ < MAX_DEPTH) {
      const inner = hit.shadowRoot.elementFromPoint(lx, ly);
      if (!inner || inner === hit) break;
      hit = inner;
    }
    return hit;
  };

  const isSameOrRelated = (a, b) => {
    if (!a || !b) return false;
    if (a === b) return true;
    try {
      if (typeof a.contains === 'function' && a.contains(b)) return true;
      if (typeof b.contains === 'function' && b.contains(a)) return true;
    } catch (_) {}
    // Check cross-shadow ancestry (e.g., hit landed on slotted light DOM or shadow child).
    let cur = b;
    let steps = 0;
    while (cur && steps++ < 64) {
      if (cur === a) return true;
      cur = parentAcross(cur);
    }
    cur = a;
    steps = 0;
    while (cur && steps++ < 64) {
      if (cur === b) return true;
      cur = parentAcross(cur);
    }
    return false;
  };

  const isStickyOrFixed = e => {
    let cur = e;
    let steps = 0;
    while (cur && steps++ < 16) {
      const cs = getComputed(cur);
      if (cs && (cs.position === 'sticky' || cs.position === 'fixed')) return true;
      cur = parentAcross(cur);
    }
    return false;
  };

  // Intersect element's rect with scrollable/clipping ancestors (virtualized lists, overflow containers).
  const scrollClippedRect = (e, offsetX, offsetY, baseClip) => {
    const r = e.getBoundingClientRect();
    let vis = intersectRect(rectFromBox(offsetX + r.x, offsetY + r.y, r.width, r.height), baseClip);
    let cur = parentAcross(e);
    let steps = 0;
    while (cur && steps++ < 64) {
      const cs = getComputed(cur);
      if (cs) {
        const ox = cs.overflowX || cs.overflow || '';
        const oy = cs.overflowY || cs.overflow || '';
        const clips = ['hidden', 'clip', 'scroll', 'auto'].some(v => ox === v || oy === v);
        if (clips && typeof cur.getBoundingClientRect === 'function') {
          const cr = cur.getBoundingClientRect();
          if (cr.width > 0 && cr.height > 0) {
            vis = intersectRect(vis, rectFromBox(offsetX + cr.x, offsetY + cr.y, cr.width, cr.height));
          }
        }
      }
      cur = parentAcross(cur);
    }
    return {raw: r, vis};
  };

  // Detect occlusion (including sticky/fixed headers) and pick an unoccluded click point inside `vis`.
  const probeVisibility = (e, doc, offsetX, offsetY, clip, frames) => {
    const {raw, vis} = scrollClippedRect(e, offsetX, offsetY, clip);
    const totalArea = Math.max(0, raw.width * raw.height);
    const visArea = Math.max(0, vis.w * vis.h);
    if (totalArea <= 0 || visArea <= 0) {
      return {ok: false, ratio: 0, occluded: true, vis, raw, clickX: 0, clickY: 0, score: 0};
    }
    const baseRatio = Math.min(1, visArea / totalArea);
    // Probe center first, then vertical/horizontal insets to escape sticky headers or floating toolbars.
    const candidates = [
      [vis.left + vis.w / 2, vis.top + vis.h / 2],
      [vis.left + vis.w / 2, vis.bottom - Math.min(4, vis.h * 0.2)],
      [vis.left + vis.w / 2, vis.top + Math.min(4, vis.h * 0.2)],
      [vis.left + vis.w * 0.25, vis.top + vis.h * 0.65],
      [vis.left + vis.w * 0.75, vis.top + vis.h * 0.65],
    ];
    let hitPoint = null;
    let hitCount = 0;
    let stickyBlocked = false;

    const pointHits = (ax, ay) => {
      if (ax < 0 || ay < 0 || ax >= innerWidth || ay >= innerHeight) return false;
      // 1. Check top-level document for sticky/fixed overlays above an iframe or main element.
      if (frames && frames.length) {
        const topRoot = deepElementFromPoint(document, ax, ay);
        const outerFrame = frames[0];
        if (topRoot && !isSameOrRelated(outerFrame, topRoot)) {
          if (isStickyOrFixed(topRoot)) stickyBlocked = true;
          return false;
        }
      }
      // 2. Check target document (piercing Shadow DOM roots) at frame-local coordinates.
      const lx = ax - offsetX;
      const ly = ay - offsetY;
      const localHit = deepElementFromPoint(doc, lx, ly);
      if (!localHit) return false;
      if (isSameOrRelated(e, localHit)) return true;
      if (isStickyOrFixed(localHit)) stickyBlocked = true;
      return false;
    };

    for (const [px, py] of candidates) {
      if (pointHits(px, py)) {
        hitCount++;
        if (!hitPoint) hitPoint = [px, py];
      }
    }

    if (!hitPoint) {
      return {ok: false, ratio: 0, occluded: true, stickyBlocked, vis, raw, clickX: 0, clickY: 0, score: 0};
    }

    const occlusionFactor = hitCount / candidates.length;
    const effectiveRatio = Math.round(Math.min(1, baseRatio * (0.4 + 0.6 * occlusionFactor)) * 1000) / 1000;
    // Shrink exposed click box if top edge was occluded by a sticky header so center hits clean area.
    let clickRect = {x: vis.left, y: vis.top, w: vis.w, h: vis.h};
    if (hitPoint[1] > vis.top + vis.h / 2 && stickyBlocked) {
      const safeTop = Math.max(vis.top, hitPoint[1] - Math.min(vis.h * 0.3, 12));
      clickRect = {x: vis.left, y: safeTop, w: vis.w, h: Math.max(2, vis.bottom - safeTop)};
    }
    return {
      ok: true,
      ratio: effectiveRatio,
      occluded: false,
      stickyBlocked,
      vis,
      raw,
      clickRect,
      clickX: hitPoint[0],
      clickY: hitPoint[1],
      score: effectiveRatio,
    };
  };

  // Traverse Document, open ShadowRoots, and same-origin iframes recursively.
  const collectedDocs = [];
  const allControls = [];
  const allAriaStates = [];
  const allActionEls = [];
  const seenRoots = new WeakSet();
  const seenEls = new WeakSet();
  let totalNodes = 0;

  const walkRoot = (root, ctx) => {
    if (!root || seenRoots.has(root) || ctx.depth > MAX_DEPTH) return;
    seenRoots.add(root);

    const els = typeof root.querySelectorAll === 'function' ? [...root.querySelectorAll('*')] : [];
    totalNodes += els.length;

    for (const el of els) {
      if (seenEls.has(el)) continue;
      seenEls.add(el);

      if (['INPUT', 'TEXTAREA', 'SELECT'].includes(el.tagName) && safe(el)) {
        allControls.push(el);
      }
      if (allAriaStates.length < 80 && (
        el.hasAttribute('aria-expanded') || el.hasAttribute('aria-selected') ||
        el.hasAttribute('aria-checked') || el.hasAttribute('aria-pressed')
      )) {
        allAriaStates.push(el);
      }
      if (matchesSel(el, selector)) {
        cache.meta.set(el, {
          doc: ctx.doc,
          frames: ctx.frames,
          shadowDepth: ctx.shadowDepth,
          frameDepth: ctx.frameDepth,
          framePath: ctx.framePath,
        });
        allActionEls.push({el, ctx});
      }

      // 1. Recursive open Shadow DOM traversal
      if (el.shadowRoot) {
        walkRoot(el.shadowRoot, {
          ...ctx,
          depth: ctx.depth + 1,
          shadowDepth: ctx.shadowDepth + 1,
        });
      }

      // 2. Recursive same-origin iframe traversal with accumulated geometry
      if (el.tagName === 'IFRAME' || el.tagName === 'FRAME') {
        if (!visible(el)) continue;
        let childDoc = null;
        try {
          childDoc = el.contentDocument;
        } catch (_) {
          childDoc = null; // cross-origin SecurityError: skip safely
        }
        if (!childDoc || !childDoc.body) continue;
        const box = iframeContentBox(el);
        if (box.w <= 0 || box.h <= 0) continue;
        const nextOffsetX = ctx.offsetX + box.x;
        const nextOffsetY = ctx.offsetY + box.y;
        const nextClip = intersectRect(ctx.clip, rectFromBox(nextOffsetX, nextOffsetY, box.w, box.h));
        if (nextClip.w <= 0 || nextClip.h <= 0) continue;
        const frameId = identity(el);
        collectedDocs.push({doc: childDoc, offsetX: nextOffsetX, offsetY: nextOffsetY, clip: nextClip});
        walkRoot(childDoc, {
          doc: childDoc,
          frames: [...ctx.frames, el],
          offsetX: nextOffsetX,
          offsetY: nextOffsetY,
          clip: nextClip,
          depth: ctx.depth + 1,
          shadowDepth: ctx.shadowDepth,
          frameDepth: ctx.frameDepth + 1,
          framePath: [...ctx.framePath, frameId],
        });
      }
    }
  };

  const rootClip = rectFromBox(0, 0, innerWidth, innerHeight);
  collectedDocs.push({doc: document, offsetX: 0, offsetY: 0, clip: rootClip});
  walkRoot(document, {
    doc: document,
    frames: [],
    offsetX: 0,
    offsetY: 0,
    clip: rootClip,
    depth: 0,
    shadowDepth: 0,
    frameDepth: 0,
    framePath: [],
  });

  const deepActiveElement = () => {
    let active = document.activeElement;
    let depth = 0;
    while (active && depth++ < MAX_DEPTH) {
      if (active.shadowRoot && active.shadowRoot.activeElement) {
        active = active.shadowRoot.activeElement;
        continue;
      }
      if (active.tagName === 'IFRAME' || active.tagName === 'FRAME') {
        try {
          if (active.contentDocument && active.contentDocument.activeElement) {
            active = active.contentDocument.activeElement;
            continue;
          }
        } catch (_) {}
      }
      break;
    }
    return active;
  };

  cache.pageKey = () => {
    const active = deepActiveElement();
    return [performance.timeOrigin, location.href, scrollX, scrollY,
      document.documentElement ? document.documentElement.scrollTop : 0,
      document.documentElement ? document.documentElement.scrollLeft : 0,
      innerWidth, innerHeight,
      active ? identity(active) : 0,
      totalNodes || document.body.getElementsByTagName('*').length,
      allControls.filter(e => e.isConnected && safe(e))
        .map(e => [identity(e), e.value, e.checked, e.selectedIndex, e.disabled, e.readOnly]),
      allAriaStates.filter(e => e.isConnected)
        .map(e => [identity(e), e.getAttribute('aria-expanded'), e.getAttribute('aria-selected'),
          e.getAttribute('aria-checked'), e.getAttribute('aria-pressed')])];
  };

  cache.guard = e => {
    if (!e?.isConnected || !visible(e)) return null;
    const scope = closestAcross(e, 'form,dialog,[role="dialog"],article,li,tr,[role="row"]') || parentAcross(e);
    return [identity(e), role(e), name(e), e.value ?? null, e.checked ?? null, e.selectedIndex ?? null,
      e.readOnly ?? null, matchesSel(e, ':disabled'), e.getAttribute('aria-disabled'),
      e.getAttribute('aria-expanded'), e.getAttribute('aria-checked'), e.getAttribute('aria-selected'),
      e.getAttribute('href'), scope?.innerText?.slice(0, 600) || ''];
  };

  cache.hitTest = nodeId => {
    const e = cache.nodes.get(nodeId);
    if (!e?.isConnected || matchesSel(e, ':disabled') || closestAcross(e, '[aria-disabled="true"],[inert]') || !visible(e)) {
      return null;
    }
    const geo = frameGeometry(e);
    if (!geo) return null;
    const meta = cache.meta.get(e);
    const vis = probeVisibility(e, geo.doc, geo.offsetX, geo.offsetY, geo.clip, meta ? meta.frames : []);
    if (!vis.ok) return null;
    return {
      x: vis.clickX,
      y: vis.clickY,
      rect: vis.clickRect,
      guard: cache.guard(e),
      visibility_score: vis.score,
    };
  };

  cache.selectOption = (nodeId, wanted) => {
    const hit = cache.hitTest(nodeId);
    if (!hit) return null;
    const e = cache.nodes.get(nodeId);
    if (!e) return null;
    if (e.tagName === 'SELECT') {
      const opts = [...e.options];
      const raw = String(wanted ?? '');
      const low = raw.trim().toLowerCase();
      let idx = -1;
      if (typeof wanted === 'number' && Number.isInteger(wanted) && wanted >= 0 && wanted < opts.length) {
        idx = wanted;
      } else {
        idx = opts.findIndex(o => o.value === raw || o.text.trim() === raw);
        if (idx < 0) idx = opts.findIndex(o => o.value.toLowerCase() === low || o.text.trim().toLowerCase() === low);
      }
      if (idx < 0 || !opts[idx] || opts[idx].disabled) return {error: 'option_not_found', guard: hit.guard};
      const opt = opts[idx];
      e.focus();
      e.selectedIndex = idx;
      e.value = opt.value;
      const Ev = (e.ownerDocument && e.ownerDocument.defaultView && e.ownerDocument.defaultView.Event) || Event;
      e.dispatchEvent(new Ev('input', {bubbles: true}));
      e.dispatchEvent(new Ev('change', {bubbles: true}));
      return {x: hit.x, y: hit.y, rect: hit.rect, guard: hit.guard,
        value: opt.value, label: opt.text.trim(), selectedIndex: idx, needsClick: false};
    }
    const raw = String(wanted ?? '').trim();
    const low = raw.toLowerCase();
    const ctrlId = e.getAttribute('aria-controls') || e.getAttribute('aria-owns') || '';
    const scope = (ctrlId && lookupById(e, ctrlId)) || closestAcross(e, '[role="listbox"],[role="menu"]') || e;
    const candidates = [...scope.querySelectorAll('[role="option"],[role="menuitemradio"],[role="tab"]')];
    const match = candidates.find(o => !matchesSel(o, ':disabled,[aria-disabled="true"]') && visible(o) &&
      (name(o).trim().toLowerCase() === low || (o.getAttribute('data-value') || '').toLowerCase() === low));
    const target = match || (['option', 'menuitemradio', 'tab'].includes(role(e)) ? e : null);
    if (!target) return {error: 'option_not_found', guard: hit.guard};
    const geo = frameGeometry(target) || frameGeometry(e);
    if (!geo) return null;
    const meta = cache.meta.get(target) || cache.meta.get(e);
    const vis = probeVisibility(target, geo.doc, geo.offsetX, geo.offsetY, geo.clip, meta ? meta.frames : []);
    if (!vis.ok) return null;
    return {x: vis.clickX, y: vis.clickY, rect: vis.clickRect, guard: hit.guard,
      value: raw || name(target).trim(), label: name(target).trim(),
      selectedIndex: match ? candidates.indexOf(match) : 0, needsClick: true};
  };

  const actions = [];
  for (const {el: e, ctx} of allActionEls) {
    if (!safe(e) || !visible(e) || matchesSel(e, ':disabled') || closestAcross(e, '[aria-disabled="true"]')) continue;
    const rname = role(e);
    if (!rname) continue;
    if (rname === 'gridcell' && typeof e.querySelector === 'function' && e.querySelector('button,[role="button"]')) continue;
    const vis = probeVisibility(e, ctx.doc, ctx.offsetX, ctx.offsetY, ctx.clip, ctx.frames);
    if (!vis.ok) continue;
    const label = name(e).replace(/\s+/g, ' ').trim().slice(0, 140) || rname;
    const editable = !e.readOnly && e.getAttribute('aria-readonly') !== 'true' &&
      (['textbox', 'searchbox', 'spinbutton'].includes(rname) ||
        (rname === 'combobox' && ['INPUT', 'TEXTAREA'].includes(e.tagName)));
    const value = 'value' in e ? String(e.value || '').slice(0, 120) :
      (e.isContentEditable || rname === 'combobox' ? (e.innerText || '').trim().slice(0, 120) : '');
    const item = {
      node: identity(e),
      role: rname,
      label,
      kind: e.tagName === 'SELECT' ? 'select' : (editable ? 'fill' : 'click'),
      editable,
      value,
      rect: vis.clickRect,
      click_point: {x: vis.clickX, y: vis.clickY},
      visibility_score: vis.score,
      visible_ratio: vis.ratio,
      occluded: vis.occluded,
      shadow_depth: ctx.shadowDepth,
      frame_depth: ctx.frameDepth,
    };
    if (ctx.framePath.length) item.frame_path = ctx.framePath;
    for (const key of ['checked', 'selected', 'expanded']) {
      const val = e.getAttribute('aria-' + key);
      if (val !== null) item[key] = val === 'true';
      else if (key === 'checked' && 'checked' in e && ['checkbox', 'radio'].includes(e.type)) item[key] = !!e.checked;
    }
    actions.push(item);
    if (actions.length >= 160) break;
  }

  const words = [];
  let length = 0;
  for (const {doc, offsetX, offsetY, clip} of collectedDocs) {
    if (length >= 3000 || !doc.body || typeof doc.createTreeWalker !== 'function') continue;
    const NF = (doc.defaultView && doc.defaultView.NodeFilter) || (typeof NodeFilter !== 'undefined' ? NodeFilter : {SHOW_TEXT: 4});
    const walker = doc.createTreeWalker(doc.body, NF.SHOW_TEXT);
    for (let n = walker.nextNode(); n && length < 3000; n = walker.nextNode()) {
      const parent = n.parentElement;
      if (!parent || ['SCRIPT', 'STYLE', 'NOSCRIPT'].includes(parent.tagName) || !visible(parent)) continue;
      const val = (n.textContent || '').replace(/\s+/g, ' ').trim();
      if (!val) continue;
      const r = parent.getBoundingClientRect();
      const vis = intersectRect(rectFromBox(offsetX + r.x, offsetY + r.y, r.width, r.height), clip);
      if (vis.w > 0 && vis.h > 0) {
        words.push(val);
        length += val.length;
      }
    }
  }

  const guards = {};
  for (const a of actions) {
    if (!(a.node in guards)) guards[a.node] = cache.guard(cache.nodes.get(a.node));
  }
  const chromeTop = Math.max(0, (window.outerHeight || innerHeight) - innerHeight);
  const chromeLeft = Math.max(0, Math.round(((window.outerWidth || innerWidth) - innerWidth) / 2));
  return {
    url: location.href,
    title: document.title,
    text: words.join('\n').slice(0, 3000),
    viewport: {
      w: innerWidth,
      h: innerHeight,
      screenX: window.screenX || 0,
      screenY: window.screenY || 0,
      outerW: window.outerWidth || innerWidth,
      outerH: window.outerHeight || innerHeight,
      chromeLeft,
      chromeTop,
      dpr: window.devicePixelRatio || 1,
    },
    actions,
    guards,
    page_key: cache.pageKey(),
  };
})()
