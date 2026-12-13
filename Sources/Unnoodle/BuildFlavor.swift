/// What kind of build this is. Test builds include developer tools (engine switches,
/// checks, logs); `bash build.sh release` turns them off in its build copy.
enum BuildFlavor {
  static let devTools = true
}
