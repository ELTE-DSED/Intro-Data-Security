(function () {
  var nav = document.querySelector('.site-nav');
  var btn = nav && nav.querySelector('.menu-icon');
  if (nav && btn) {
    function closeNav() {
      nav.classList.remove('is-open');
      btn.setAttribute('aria-expanded', 'false');
    }
    btn.addEventListener('click', function () {
      var open = nav.classList.toggle('is-open');
      btn.setAttribute('aria-expanded', open ? 'true' : 'false');
    });
    document.addEventListener('click', function (e) {
      if (nav.classList.contains('is-open') && !nav.contains(e.target)) closeNav();
    });
    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape' && nav.classList.contains('is-open')) closeNav();
    });
  }

  // Wrap standalone markdown tables so they scroll horizontally on narrow phones.
  document.querySelectorAll('.home-main table, .post-content table').forEach(function (tbl) {
    if (tbl.closest('.table-scroll')) return;
    var wrap = document.createElement('div');
    wrap.className = 'table-scroll';
    tbl.parentNode.insertBefore(wrap, tbl);
    wrap.appendChild(tbl);
  });

  // Add one-click Copy buttons to fenced code blocks.
  function fallbackCopy(text) {
    return new Promise(function (resolve, reject) {
      var ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      try {
        document.execCommand('copy');
        resolve();
      } catch (err) {
        reject(err);
      } finally {
        document.body.removeChild(ta);
      }
    });
  }

  function copyText(text) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      return navigator.clipboard.writeText(text).catch(function () {
        return fallbackCopy(text);
      });
    }
    return fallbackCopy(text);
  }

  document.querySelectorAll('.home-main pre, .post-content pre').forEach(function (pre) {
    var code = pre.querySelector('code');
    if (!code) return;
    var container = pre.closest('.highlighter-rouge') || pre;
    if (container.classList.contains('code-block-wrap')) return;

    var wrap = document.createElement('div');
    wrap.className = 'code-block-wrap';
    container.parentNode.insertBefore(wrap, container);
    wrap.appendChild(container);

    var copyBtn = document.createElement('button');
    copyBtn.type = 'button';
    copyBtn.className = 'code-copy-btn';
    copyBtn.setAttribute('aria-label', 'Copy code to clipboard');
    copyBtn.innerHTML = '<i class="far fa-copy" aria-hidden="true"></i><span>Copy</span>';

    var timer = null;
    copyBtn.addEventListener('click', function () {
      copyText(code.innerText.replace(/\n$/, '')).then(function () {
        copyBtn.classList.add('is-copied');
        copyBtn.innerHTML = '<i class="fas fa-check" aria-hidden="true"></i><span>Copied</span>';
        if (timer) clearTimeout(timer);
        timer = setTimeout(function () {
          copyBtn.classList.remove('is-copied');
          copyBtn.innerHTML = '<i class="far fa-copy" aria-hidden="true"></i><span>Copy</span>';
        }, 1800);
      });
    });

    wrap.appendChild(copyBtn);
  });

  // Auto-populate TOC list from h2[id] headings when marked data-auto-toc.
  var autoList = document.querySelector('.page-toc-list[data-auto-toc="true"]');
  if (autoList) {
    var headings = document.querySelectorAll('.home-main h2[id], .post-content h2[id]');
    headings.forEach(function (h) {
      var li = document.createElement('li');
      var a = document.createElement('a');
      a.href = '#' + h.id;
      a.textContent = h.textContent.trim();
      li.appendChild(a);
      autoList.appendChild(li);
    });
    if (!headings.length) {
      var tocNav = autoList.closest('.page-toc');
      if (tocNav) tocNav.style.display = 'none';
    }
  }

  var links = Array.prototype.slice.call(document.querySelectorAll('.page-toc-list a'));
  if (!links.length) return;

  var items = links.map(function (a) {
    var href = a.getAttribute('href') || '';
    var id = href.charAt(0) === '#' ? href.slice(1) : '';
    return { link: a, el: id ? document.getElementById(id) : null };
  }).filter(function (x) { return x.el; });

  if (!items.length) return;

  function setActive(activeLink) {
    links.forEach(function (a) {
      var isCurrent = a === activeLink;
      a.classList.toggle('is-active', isCurrent);
      if (isCurrent) {
        a.setAttribute('aria-current', 'location');
      } else {
        a.removeAttribute('aria-current');
      }
    });
  }

  var ticking = false;
  var OFFSET = 120;

  function updateActive() {
    ticking = false;
    var scrollPos = window.scrollY || window.pageYOffset;
    var atBottom = (window.innerHeight + scrollPos) >= (document.documentElement.scrollHeight - 4);

    if (atBottom) {
      setActive(items[items.length - 1].link);
      return;
    }

    var current = items[0];
    for (var i = 0; i < items.length; i++) {
      if (items[i].el.getBoundingClientRect().top <= OFFSET) {
        current = items[i];
      } else {
        break;
      }
    }
    setActive(current.link);
  }

  function onScroll() {
    if (!ticking) {
      ticking = true;
      window.requestAnimationFrame(updateActive);
    }
  }

  window.addEventListener('scroll', onScroll, { passive: true });
  window.addEventListener('resize', onScroll, { passive: true });
  window.addEventListener('hashchange', updateActive);

  links.forEach(function (a) {
    a.addEventListener('click', function () { setActive(a); });
  });

  updateActive();
})();

(function () {
  var root = document.querySelector('.site-search');
  if (!root) return;

  var input = root.querySelector('.site-search-input');
  var clearBtn = root.querySelector('.site-search-clear');
  var panel = root.querySelector('.site-search-results');
  var searchUrl = root.getAttribute('data-search-url');
  if (!input || !panel || !searchUrl) return;

  var index = null;
  var loading = null;
  var selectedIdx = -1;

  function loadIndex() {
    if (index) return Promise.resolve(index);
    if (!loading) {
      loading = fetch(searchUrl)
        .then(function (r) { return r.json(); })
        .then(function (data) { index = Array.isArray(data) ? data : []; return index; })
        .catch(function () { index = []; return index; });
    }
    return loading;
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function highlight(text, tokens) {
    var safe = escapeHtml(text);
    var escaped = tokens
      .filter(Boolean)
      .map(function (tok) { return tok.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'); });
    if (!escaped.length) return safe;
    return safe.replace(new RegExp('(' + escaped.join('|') + ')', 'gi'), '<mark>$1</mark>');
  }

  function makeSnippet(text, tokens) {
    if (!text) return '';
    var lower = text.toLowerCase();
    var pos = -1;
    for (var i = 0; i < tokens.length; i++) {
      var idx = lower.indexOf(tokens[i]);
      if (idx !== -1 && (pos === -1 || idx < pos)) pos = idx;
    }
    if (pos === -1 || text.length <= 140) {
      return text.slice(0, 140) + (text.length > 140 ? '…' : '');
    }
    var start = Math.max(0, pos - 40);
    var slice = text.slice(start, start + 140);
    return (start > 0 ? '…' : '') + slice + (start + 140 < text.length ? '…' : '');
  }

  function search(query) {
    var tokens = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
    if (!tokens.length) return [];

    var scored = [];
    (index || []).forEach(function (doc) {
      var title = (doc.title || '').toLowerCase();
      var text = (doc.text || '').toLowerCase();
      var type = (doc.type || '').toLowerCase();
      var date = (doc.date || '').toLowerCase();
      var mod = (doc.module || '').toLowerCase();
      var hay = title + ' ' + text + ' ' + type + ' ' + date + ' ' + mod;

      for (var i = 0; i < tokens.length; i++) {
        if (hay.indexOf(tokens[i]) === -1) return;
      }

      var score = 0;
      tokens.forEach(function (t) {
        if (title.indexOf(t) !== -1) score += 10;
        if (title.indexOf(t) === 0) score += 5;
        if (type.indexOf(t) !== -1 || mod.indexOf(t) !== -1) score += 4;
        if (date.indexOf(t) !== -1) score += 3;
        if (text.indexOf(t) !== -1) score += 1;
      });
      if (doc.type === 'Lab') score += 2;
      if (doc.type === 'Module') score += 1;

      scored.push({ doc: doc, score: score });
    });

    scored.sort(function (a, b) { return b.score - a.score; });
    return scored.slice(0, 8).map(function (s) { return s.doc; });
  }

  function closePanel() {
    panel.hidden = true;
    selectedIdx = -1;
  }

  function updateSelection() {
    var links = panel.querySelectorAll('.site-search-item a');
    links.forEach(function (a, i) {
      a.classList.toggle('is-selected', i === selectedIdx);
      if (i === selectedIdx) a.scrollIntoView({ block: 'nearest' });
    });
  }

  function render(query) {
    var q = query.trim();
    root.classList.toggle('has-query', q.length > 0);
    if (!q) {
      closePanel();
      return;
    }

    var tokens = q.toLowerCase().split(/\s+/).filter(Boolean);
    var results = search(q);
    selectedIdx = -1;

    if (!results.length) {
      panel.innerHTML = '<div class="site-search-empty">No matches for &ldquo;' + escapeHtml(q) + '&rdquo;</div>';
      panel.hidden = false;
      return;
    }

    var html = '<ul class="site-search-list">';
    results.forEach(function (doc) {
      var badgeSlug = (doc.type || 'page').toLowerCase().replace(/[^a-z0-9]+/g, '-');
      var snippet = makeSnippet(doc.text || '', tokens);
      html += '<li class="site-search-item">' +
        '<a href="' + escapeHtml(doc.url) + '">' +
          '<div class="site-search-item-head">' +
            '<span class="site-search-badge badge-' + badgeSlug + '">' + escapeHtml(doc.type || 'Page') + '</span>' +
            '<span class="site-search-item-title">' + highlight(doc.title || '', tokens) + '</span>' +
            (doc.date ? '<span class="site-search-item-meta">' + escapeHtml(doc.date) + '</span>' : '') +
          '</div>' +
          (snippet ? '<p class="site-search-item-snippet">' + highlight(snippet, tokens) + '</p>' : '') +
        '</a>' +
      '</li>';
    });
    html += '</ul>';
    panel.innerHTML = html;
    panel.hidden = false;
  }

  input.addEventListener('focus', function () {
    loadIndex().then(function () {
      if (input.value.trim()) render(input.value);
    });
  });

  input.addEventListener('input', function () {
    var val = input.value;
    loadIndex().then(function () { render(val); });
  });

  input.addEventListener('keydown', function (e) {
    var links = panel.querySelectorAll('.site-search-item a');
    if (e.key === 'Escape') {
      closePanel();
      input.blur();
      return;
    }
    if (panel.hidden || !links.length) return;
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      selectedIdx = (selectedIdx + 1) % links.length;
      updateSelection();
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      selectedIdx = (selectedIdx - 1 + links.length) % links.length;
      updateSelection();
    } else if (e.key === 'Enter' && selectedIdx >= 0) {
      e.preventDefault();
      links[selectedIdx].click();
    }
  });

  if (clearBtn) {
    clearBtn.addEventListener('click', function () {
      input.value = '';
      root.classList.remove('has-query');
      closePanel();
      input.focus();
    });
  }

  document.addEventListener('click', function (e) {
    if (!root.contains(e.target)) closePanel();
  });

  document.addEventListener('keydown', function (e) {
    if (e.key !== '/' || e.ctrlKey || e.metaKey || e.altKey) return;
    var tag = (document.activeElement && document.activeElement.tagName || '').toLowerCase();
    if (tag === 'input' || tag === 'textarea' || tag === 'select' || (document.activeElement && document.activeElement.isContentEditable)) return;
    e.preventDefault();
    input.focus();
  });
})();

(function () {
  var header = document.querySelector('.site-header');
  var spacer = document.querySelector('.site-header-spacer');
  var backToTop = document.querySelector('.back-to-top');
  var isScrolled = false;

  function syncSpacer() {
    if (header && spacer && !isScrolled) {
      spacer.style.height = header.offsetHeight + 'px';
    }
  }

  function updateScrollChrome() {
    var scrollY = window.scrollY || window.pageYOffset;

    if (header) {
      if (!isScrolled && scrollY > 60) {
        isScrolled = true;
        header.classList.add('is-scrolled');
      } else if (isScrolled && scrollY < 20) {
        isScrolled = false;
        header.classList.remove('is-scrolled');
      }
    }

    if (backToTop) {
      backToTop.classList.toggle('is-visible', scrollY > 300);
    }
  }

  var ticking = false;
  function onScroll() {
    if (!ticking) {
      ticking = true;
      window.requestAnimationFrame(function () {
        ticking = false;
        updateScrollChrome();
      });
    }
  }

  window.addEventListener('scroll', onScroll, { passive: true });
  window.addEventListener('resize', function () {
    syncSpacer();
    onScroll();
  }, { passive: true });

  syncSpacer();
  updateScrollChrome();

  if (backToTop) {
    var reducedMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    backToTop.addEventListener('click', function () {
      window.scrollTo({ top: 0, behavior: reducedMotion ? 'auto' : 'smooth' });
    });
  }
})();
