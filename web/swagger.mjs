import { copyFile, mkdir } from "node:fs/promises"

await mkdir("dist/swagger", { recursive: true })
for (const name of [
  "swagger-ui.css",
  "swagger-ui-bundle.js",
  "LICENSE",
  "NOTICE",
  "swagger-ui-bundle.js.LICENSE.txt",
]) {
  await copyFile("node_modules/swagger-ui-dist/" + name, "dist/swagger/" + name)
}

await mkdir("dist/licenses", { recursive: true })
for (const pkg of ["react", "react-dom", "scheduler", "lucide-react", "@fontsource-variable/inter"]) {
  await copyFile("node_modules/" + pkg + "/LICENSE", "dist/licenses/" + pkg.split("/").pop() + ".txt")
}
