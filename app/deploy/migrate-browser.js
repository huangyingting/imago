// Run in the browser console; export on the old origin and import on the new one.
(() => {
  const oldPrefix = 'krea2-studio';
  const newPrefix = 'imago-studio';
  const storages = { local: globalThis.localStorage, session: globalThis.sessionStorage };

  function targetKey(key) {
    if (typeof key !== 'string') return null;
    if (key === oldPrefix || key.startsWith(oldPrefix + '-') || key.startsWith(oldPrefix + ':')) {
      return newPrefix + key.slice(oldPrefix.length);
    }
    if (key === newPrefix || key.startsWith(newPrefix + '-') || key.startsWith(newPrefix + ':')) return key;
    return null;
  }

  function migrate() {
    for (const storage of Object.values(storages)) {
      for (const key of Object.keys(storage)) {
        if (!key.startsWith(oldPrefix)) continue;
        const target = targetKey(key);
        if (!target) continue;
        if (storage.getItem(target) === null) storage.setItem(target, storage.getItem(key));
        storage.removeItem(key);
      }
    }
  }

  function exportData() {
    const data = { schema: 1, local: {}, session: {} };
    for (const [name, storage] of Object.entries(storages)) {
      for (const key of Object.keys(storage)) {
        const target = targetKey(key);
        if (target) data[name][target] = storage.getItem(target) ?? storage.getItem(key);
      }
    }
    return data;
  }

  function importData(data) {
    if (!data || data.schema !== 1 || !data.local || !data.session ||
        typeof data.local !== 'object' || Array.isArray(data.local) ||
        typeof data.session !== 'object' || Array.isArray(data.session)) {
      throw new Error('Invalid Imago browser migration file');
    }
    for (const entries of [data.local, data.session]) {
      for (const [key, value] of Object.entries(entries)) {
        if (!targetKey(key) || typeof value !== 'string') throw new Error('Invalid Imago browser storage entry');
      }
    }
    const written = [];
    try {
      for (const [name, storage] of Object.entries(storages)) {
        for (const [key, value] of Object.entries(data[name])) {
          const target = targetKey(key);
          if (storage.getItem(target) === null) {
            storage.setItem(target, value);
            written.push([storage, target]);
          }
        }
      }
    } catch (error) {
      for (const [storage, key] of written.reverse()) storage.removeItem(key);
      throw error;
    }
  }

  function download() {
    const blob = new Blob([JSON.stringify(exportData())], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = 'imago-browser-migration.json';
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function upload() {
    const input = document.createElement('input');
    input.type = 'file';
    input.accept = 'application/json,.json';
    input.addEventListener('change', async () => {
      const file = input.files?.[0];
      if (!file) return;
      if (file.size > 10 * 1024 * 1024) throw new Error('Imago browser migration file exceeds 10 MiB');
      importData(JSON.parse(await file.text()));
    });
    input.click();
  }

  globalThis.imagoBrowserMigration = { migrate, exportData, importData, export: download, import: upload };
  migrate();
})();
