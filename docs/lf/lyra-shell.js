/* Lyra Forge open source: one light/dark switch, remembered across every tool's site.
   GENERATED COPY. Source: lavallee/kit estate/lyra-shell.js. Load it in <head>. */
(function () {
  var root = document.documentElement, key = 'adm-theme', saved
  try { saved = localStorage.getItem(key) } catch (e) {}
  root.setAttribute('data-theme', saved === 'dark' ? 'dark' : 'light')
  document.addEventListener('DOMContentLoaded', function () {
    var b = document.querySelector('.lf-theme')
    if (!b) return
    function label() { b.textContent = root.getAttribute('data-theme') === 'dark' ? 'Light' : 'Dark' }
    b.addEventListener('click', function () {
      var next = root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark'
      root.setAttribute('data-theme', next)
      try { localStorage.setItem(key, next) } catch (e) {}
      label()
    })
    label()
  })
})()
