# AR Face Mesh · GitHub Pages

這是一個可放到 GitHub Pages 的純前端 Web AR 範例。它用 MediaPipe Face Landmarker 追蹤臉部網格，再以三角形網格貼合提供的人臉貼圖；另一個選項會把網格分成法國藍、白、紅三色。

## 部署

1. 到 GitHub 建立名稱為 `AR-Face-Mesh` 的 **Public** repository。
2. 將此資料夾內所有檔案與 `assets/`、`vendor/` 資料夾上傳到 repository 根目錄並 commit。
3. 開啟 **Settings → Pages**，選 **Deploy from a branch**、`main`、`/(root)`，再按 **Save**。
4. Pages 顯示網址後，用 iPhone Safari 開啟並按「啟動攝影機」。首次使用需允許相機並保持網路連線。

## 檔案

- `index.html`：頁面與相機操作介面
- `app.mjs`：MediaPipe Face Landmarker 與貼圖網格變形
- `style.css`：手機版介面樣式
- `assets/face_texture.jpg`：提供的臉部貼圖
- `vendor/README.txt`：執行時載入的外部模型與程式庫說明
- `.nojekyll`：避免 GitHub Pages 的 Jekyll 處理隱藏資源

相機影像只在瀏覽器本機即時處理；程式庫和追蹤模型會從 jsDelivr 與 Google MediaPipe 模型儲存空間載入。Public repository 會公開貼圖檔案。
