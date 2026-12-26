import { readFileSync, writeFileSync } from 'node:fs'
import { resolve } from 'node:path'

// This app has one eager entry point. Fail if the build starts splitting assets.
const read = name => readFileSync(resolve('dist', name), 'utf8')
const page = read('index.html')
  .replace(/<link [^>]*href="(\.\/assets\/[^"]+\.css)"[^>]*>/, (_, name) =>
    '<style>' + read(name) + '</style>')
  .replace(/<script [^>]*src="(\.\/assets\/[^"]+\.js)"[^>]*><\/script>/, (_, name) =>
    '<script type="module">' + read(name).replace(/<\/script/gi, '<\\/script') + '</script>')
if (!page.includes('<style>') || !page.includes('<script type="module">') ||
    /<(link|script) [^>]*(href|src)="\./.test(page)) {
  throw new Error('Unexpected Vite assets, inspect dist/index.html')
}
writeFileSync(resolve('dist', 'MedicineRAG.html'), page)
