// Run once in the browser console on the Imago origin after deployment.
(() => {
  for (const storage of [localStorage, sessionStorage]) {
    for (const key of Object.keys(storage)) {
      if (!key.startsWith('krea2-studio')) continue;
      const target = key.replace('krea2-studio', 'imago-studio');
      if (storage.getItem(target) === null) storage.setItem(target, storage.getItem(key));
      storage.removeItem(key);
    }
  }
})();
