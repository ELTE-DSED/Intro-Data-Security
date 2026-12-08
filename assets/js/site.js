(function () {
  var nav = document.querySelector('.site-nav');
  var btn = nav && nav.querySelector('.menu-icon');
  if (nav && btn) {
    btn.addEventListener('click', function () {
      var open = nav.classList.toggle('is-open');
      btn.setAttribute('aria-expanded', open ? 'true' : 'false');
    });
  }

  var links = Array.prototype.slice.call(document.querySelectorAll('.page-toc-list a'));
  if (!links.length || !('IntersectionObserver' in window)) return;

  var items = links.map(function (a) {
    var id = a.getAttribute('href').slice(1);
    return { link: a, el: document.getElementById(id) };
  }).filter(function (x) { return x.el; });

  function setActive(link) {
    links.forEach(function (a) { a.classList.toggle('is-active', a === link); });
  }

  var observer = new IntersectionObserver(function (entries) {
    entries.forEach(function (entry) {
      if (entry.isIntersecting) {
        var match = items.find(function (x) { return x.el === entry.target; });
        if (match) setActive(match.link);
      }
    });
  }, { rootMargin: '0px 0px -70% 0px', threshold: 0 });

  items.forEach(function (x) { observer.observe(x.el); });
})();
