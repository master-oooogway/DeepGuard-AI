chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.create({
    id: "deepguard-analyze",
    title: "Analyze with DeepGuard AI",
    contexts: ["image"]
  });
});

chrome.contextMenus.onClicked.addListener(async (info) => {
  if (info.menuItemId !== "deepguard-analyze") return;

  await chrome.storage.local.set({
    selectedImage: info.srcUrl
  });

  chrome.tabs.create({
    url: chrome.runtime.getURL("popup.html")
  });
});
