(() => {
  if (!document.body) return null;
  const cache = window.__jevFast ||= {ids: new WeakMap(), nodes: new Map(), next: 1};
  const identity = e => {
    if (!cache.ids.has(e)) cache.ids.set(e, cache.next++);
    const id = cache.ids.get(e);
    cache.nodes.set(id, e);
    return id;
  };
  for (const [id, e] of cache.nodes) if (!e.isConnected) cache.nodes.delete(id);
  const safe = e => !['password', 'file', 'hidden'].includes(e.type);
  const visible = e => !e.closest('[aria-hidden="true"],[inert]') &&
    (typeof e.checkVisibility === 'function'
      ? e.checkVisibility({checkOpacity: true, checkVisibilityCSS: true})
      : (e.offsetWidth > 0 || e.offsetHeight > 0));
  const name = (e, seen = new Set()) => {
    if (!e || seen.has(e)) return '';
    seen.add(e);
    const referenced = (e.getAttribute('aria-labelledby') || '').split(/\s+/)
      .map(id => name(document.getElementById(id), seen)).filter(Boolean).join(' ');
    return referenced || e.getAttribute('aria-label') ||
      [...(e.labels || [])].map(l => name(l, seen)).filter(Boolean).join(' ') ||
      (['button', 'submit', 'reset'].includes(e.type) ? e.value : '') || e.getAttribute('alt') ||
      (e.tagName === 'INPUT' ? '' : [...e.childNodes].map(n => n.nodeType === 3 ? n.textContent :
        n.nodeType === 1 && n.getAttribute('aria-hidden') !== 'true' ? name(n, seen) : '').join(' ').trim()) ||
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
  cache.pageKey = () => [performance.timeOrigin, location.href, scrollX, scrollY,
    document.documentElement ? document.documentElement.scrollTop : 0,
    document.documentElement ? document.documentElement.scrollLeft : 0,
    innerWidth, innerHeight,
    document.activeElement ? identity(document.activeElement) : 0,
    document.body.getElementsByTagName('*').length,
    [...document.querySelectorAll('input,textarea,select')].filter(safe)
      .map(e => [identity(e), e.value, e.checked, e.selectedIndex, e.disabled, e.readOnly]),
    [...document.querySelectorAll('[aria-expanded],[aria-selected],[aria-checked],[aria-pressed]')]
      .slice(0, 80)
      .map(e => [identity(e), e.getAttribute('aria-expanded'), e.getAttribute('aria-selected'),
        e.getAttribute('aria-checked'), e.getAttribute('aria-pressed')])];
  cache.guard = e => {
    if (!e?.isConnected || !visible(e)) return null;
    const scope = e.closest('form,dialog,[role="dialog"],article,li,tr,[role="row"]') || e.parentElement;
    return [identity(e), role(e), name(e), e.value ?? null, e.checked ?? null, e.selectedIndex ?? null,
      e.readOnly ?? null, e.matches(':disabled'), e.getAttribute('aria-disabled'),
      e.getAttribute('aria-expanded'), e.getAttribute('aria-checked'), e.getAttribute('aria-selected'),
      e.getAttribute('href'), scope?.innerText?.slice(0, 600) || ''];
  };
  cache.hitTest = nodeId => {
    const e = cache.nodes.get(nodeId);
    if (!e?.isConnected || e.matches(':disabled') || e.closest('[aria-disabled="true"],[inert]') || !visible(e)) {
      return null;
    }
    const r = e.getBoundingClientRect(), x = r.x + r.width / 2, y = r.y + r.height / 2;
    if (r.width <= 0 || r.height <= 0 || x < 0 || y < 0 || x >= innerWidth || y >= innerHeight) return null;
    const top = document.elementFromPoint(x, y);
    if (!top || (!e.contains(top) && !top.contains(e))) return null;
    return {x, y, rect: {x: r.x, y: r.y, w: r.width, h: r.height}, guard: cache.guard(e)};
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
      e.dispatchEvent(new Event('input', {bubbles: true}));
      e.dispatchEvent(new Event('change', {bubbles: true}));
      return {x: hit.x, y: hit.y, rect: hit.rect, guard: hit.guard,
        value: opt.value, label: opt.text.trim(), selectedIndex: idx, needsClick: false};
    }
    const raw = String(wanted ?? '').trim();
    const low = raw.toLowerCase();
    const ctrlId = e.getAttribute('aria-controls') || e.getAttribute('aria-owns') || '';
    const scope = (ctrlId && document.getElementById(ctrlId)) || e.closest('[role="listbox"],[role="menu"]') || e;
    const candidates = [...scope.querySelectorAll('[role="option"],[role="menuitemradio"],[role="tab"]')];
    const match = candidates.find(o => !o.matches(':disabled,[aria-disabled="true"]') && visible(o) &&
      (name(o).trim().toLowerCase() === low || (o.getAttribute('data-value') || '').toLowerCase() === low));
    const target = match || (['option', 'menuitemradio', 'tab'].includes(role(e)) ? e : null);
    if (!target) return {error: 'option_not_found', guard: hit.guard};
    const tr = target.getBoundingClientRect();
    const tx = tr.x + tr.width / 2, ty = tr.y + tr.height / 2;
    if (tr.width <= 0 || tr.height <= 0 || tx < 0 || ty < 0 || tx >= innerWidth || ty >= innerHeight) return null;
    const top = document.elementFromPoint(tx, ty);
    if (!top || (!target.contains(top) && !top.contains(target))) return null;
    return {x: tx, y: ty, rect: {x: tr.x, y: tr.y, w: tr.width, h: tr.height}, guard: hit.guard,
      value: raw || name(target).trim(), label: name(target).trim(),
      selectedIndex: match ? candidates.indexOf(match) : 0, needsClick: true};
  };
  const actions = [];
  for (const e of document.querySelectorAll(selector)) {
    if (!safe(e) || !visible(e) || e.matches(':disabled') || e.closest('[aria-disabled="true"]')) continue;
    const r = e.getBoundingClientRect(), x = r.x + r.width / 2, y = r.y + r.height / 2, rname = role(e);
    if (!rname || r.width <= 0 || r.height <= 0 || x < 0 || y < 0 || x >= innerWidth || y >= innerHeight) continue;
    if (rname === 'gridcell' && e.querySelector('button,[role="button"]')) continue;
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
      rect: {x: r.x, y: r.y, w: r.width, h: r.height},
    };
    for (const key of ['checked', 'selected', 'expanded']) {
      const val = e.getAttribute('aria-' + key);
      if (val !== null) item[key] = val;
    }
    if (['checkbox', 'radio'].includes(e.type)) item.checked = String(e.checked);
    actions.push(item);
    if (actions.length >= 250) break;
  }
  const words = [], walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  const range = document.createRange();
  let node, length = 0;
  while ((node = walker.nextNode()) && length < 3000) {
    const val = node.textContent.trim(), parent = node.parentElement;
    if (!val || !parent || parent.closest('script,style,noscript,template') || !visible(parent)) continue;
    range.selectNodeContents(node);
    const r = range.getBoundingClientRect();
    if (r.width > 0 && r.height > 0 && r.bottom > 0 && r.top < innerHeight && r.right > 0 && r.left < innerWidth) {
      words.push(val);
      length += val.length;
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
