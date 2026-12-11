# 01. Setup

Everything here is free and runs fine on a low-end laptop. You do **not** need Python, Node.js, npm or a GPU.

## 1. Install the tools

1. **Google Chrome** or **Microsoft Edge** (latest). Firefox works too, but test in Chrome first.
2. **VS Code**: https://code.visualstudio.com
3. In VS Code, open Extensions (Ctrl+Shift+X) and install **Live Server** (by Ritwick Dey). It serves the site at `http://127.0.0.1:5500`, which the camera needs.
4. **Git**: https://git-scm.com/downloads (keep the default options).
5. A **GitHub account**: https://github.com. Optional but easier: **GitHub Desktop** (https://desktop.github.com) if you don't like the command line.

Check Git works. Open a terminal (in VS Code: Terminal > New Terminal) and run:

```bash
git --version
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

## 2. Create the project folder

Create this structure (empty files are fine for now; you will fill them from `03_BUILD_GUIDE.md`):

```text
signspeak/
├── index.html
├── test.html
├── css/style.css
├── js/app.js
├── js/model.js
├── js/normalize.js
├── js/sentence.js
├── js/speech.js
├── js/test.js
└── models/mlp/        (empty folder; put a file named .gitkeep inside so Git keeps it)
```

On Windows PowerShell, from the folder where you want the project:

```powershell
mkdir signspeak, signspeak\css, signspeak\js, signspeak\models\mlp
cd signspeak
ni index.html, test.html, css\style.css, js\app.js, js\model.js, js\normalize.js, js\sentence.js, js\speech.js, js\test.js, models\mlp\.gitkeep
```

On macOS/Linux:

```bash
mkdir -p signspeak/{css,js,models/mlp} && cd signspeak
touch index.html test.html css/style.css js/{app,model,normalize,sentence,speech,test}.js models/mlp/.gitkeep
```

## 3. Open it in VS Code

File > Open Folder > `signspeak`.

## 4. Golden rules

- **Never** open `index.html` by double-clicking it (`file://...`). The camera and model loading break. Always right-click `index.html` > **Open with Live Server**.
- Use `http://127.0.0.1:5500` or `http://localhost:5500`. Browsers allow the camera on localhost without HTTPS.
- Keep the browser DevTools console open (F12 > Console) while testing. Every error shows up there.
- If the laptop gets slow, close other Chrome tabs. The page itself is light.

Next: [02_INTERFACE_CONTRACT.md](02_INTERFACE_CONTRACT.md)
