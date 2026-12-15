Package everything under /app/src (every regular file, recursively, given by absolute path) into
/app/dist/release.pk with the in-house `pack` tool, at compression level 9 and with an embedded manifest.
The release pipeline checks the bundle with `pack verify` and `pack list`.
