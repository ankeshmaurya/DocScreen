import type { ScreeningResponse } from "./api/client";

const DATABASE = "docscreen-reviewer";
const STORE = "screenings";

function openDatabase(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DATABASE, 1);
    request.onupgradeneeded = () => request.result.createObjectStore(STORE, { keyPath: "id" });
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

export async function saveHistory(result: ScreeningResponse) {
  const database = await openDatabase();
  await new Promise<void>((resolve, reject) => {
    const request = database.transaction(STORE, "readwrite").objectStore(STORE).put(result);
    request.onsuccess = () => resolve();
    request.onerror = () => reject(request.error);
  });
  database.close();
}

export async function listHistory(): Promise<ScreeningResponse[]> {
  const database = await openDatabase();
  const values = await new Promise<ScreeningResponse[]>((resolve, reject) => {
    const request = database.transaction(STORE, "readonly").objectStore(STORE).getAll();
    request.onsuccess = () => resolve((request.result as ScreeningResponse[]).sort((a, b) => b.created_at.localeCompare(a.created_at)));
    request.onerror = () => reject(request.error);
  });
  database.close();
  return values;
}

export async function deleteHistory(id: string) {
  const database = await openDatabase();
  database.transaction(STORE, "readwrite").objectStore(STORE).delete(id);
  database.close();
}

export async function clearHistory() {
  const database = await openDatabase();
  database.transaction(STORE, "readwrite").objectStore(STORE).clear();
  database.close();
}
