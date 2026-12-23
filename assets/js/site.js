(function () {
  var nav = document.querySelector('.site-nav');
  var btn = nav && nav.querySelector('.menu-icon');
  if (nav && btn) {
    btn.addEventListener('click', function () {
      var open = nav.classList.toggle('is-open');
      btn.setAttribute('aria-expanded', open ? 'true' : 'false');
    });
  }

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
