/*! coi-serviceworker - Cross-Origin Isolation Service Worker for Static Hosting (GitHub Pages)
 * Enables SharedArrayBuffer and multithreaded WebAssembly without custom server headers.
 */
if (typeof window === 'undefined') {
  self.addEventListener('install', () => self.skipWaiting());
  self.addEventListener('activate', (event) => event.waitUntil(self.clients.claim()));

  self.addEventListener('message', (ev) => {
    if (ev.data && ev.data.type === 'deregister') {
      self.registration
        .unregister()
        .then(() => self.clients.matchAll())
        .then((clients) => {
          clients.forEach((client) => client.navigate(client.url));
        });
    }
  });

  self.addEventListener('fetch', (event) => {
    const req = event.request;
    if (req.cache === 'only-if-cached' && req.mode !== 'same-origin') {
      return;
    }

    const request =
      req.mode === 'no-cors'
        ? new Request(req.url, { ...req, credentials: 'omit' })
        : req;

    event.respondWith(
      fetch(request)
        .then((response) => {
          if (response.status === 0) {
            return response;
          }
          const newHeaders = new Headers(response.headers);
          newHeaders.set('Cross-Origin-Embedder-Policy', 'require-corp');
          newHeaders.set('Cross-Origin-Opener-Policy', 'same-origin');
          newHeaders.set('Cross-Origin-Resource-Policy', 'cross-origin');

          return new Response(response.body, {
            status: response.status,
            statusText: response.statusText,
            headers: newHeaders,
          });
        })
        .catch((e) => {
          console.error('[coi-serviceworker] fetch error:', e);
          return fetch(req);
        }),
    );
  });
} else {
  (() => {
    const reloadedBySelf = window.sessionStorage.getItem('coiReloadedBySelf');
    window.sessionStorage.removeItem('coiReloadedBySelf');

    if (window.crossOriginIsolated) {
      return;
    }
    // Avoid reload loops inside cross-origin parent iframes where top-level COOP blocks isolation
    const isTopLevel = (() => {
      try {
        return window.self === window.top;
      } catch {
        return false;
      }
    })();

    if (!window.isSecureContext || !('serviceWorker' in navigator)) {
      return;
    }

    const swUrl = new URL('./coi-serviceworker.js', window.location.href).href;
    navigator.serviceWorker
      .register(swUrl)
      .then((registration) => {
        registration.addEventListener('updatefound', () => {
          const worker = registration.installing;
          if (!worker) return;
          worker.addEventListener('statechange', () => {
            if (worker.state === 'activated' && !window.crossOriginIsolated && isTopLevel && !reloadedBySelf) {
              window.sessionStorage.setItem('coiReloadedBySelf', '1');
              window.location.reload();
            }
          });
        });

        if (registration.active && !navigator.serviceWorker.controller && isTopLevel && !reloadedBySelf) {
          window.sessionStorage.setItem('coiReloadedBySelf', '1');
          window.location.reload();
        }
      })
      .catch(() => {
        // Gracefully continue without COI if SW registration is blocked by preview sandbox
      });
  })();
}
