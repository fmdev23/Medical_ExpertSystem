import { once } from 'node:events'
import { execFileSync } from 'node:child_process'
import { asyncBufferFromFile, parquetMetadataAsync, parquetReadObjects } from '../artifacts/deps/hyparquet/src/node.js'

const [python, path, ...columns] = process.argv.slice(2)
const file = await asyncBufferFromFile(path)
const metadata = await parquetMetadataAsync(file)
const decompress = 'import sys; from compression import zstd; sys.stdout.buffer.write(zstd.decompress(sys.stdin.buffer.read()))'
const compressors = {
  ZSTD: (input, expected) => execFileSync(python, ['-B', '-c', decompress], {
    input, maxBuffer: expected + 1024, windowsHide: true
  })
}

let rowStart = 0
for (const group of metadata.row_groups) {
  const rowEnd = rowStart + Number(group.num_rows)
  const rows = await parquetReadObjects({ file, metadata, columns, rowStart, rowEnd, compressors })
  for (const row of rows) {
    const line = JSON.stringify(row, (_, value) => typeof value === 'bigint' ? Number(value) : value)
    if (!process.stdout.write(line + '\n')) await once(process.stdout, 'drain')
  }
  rowStart = rowEnd
}
