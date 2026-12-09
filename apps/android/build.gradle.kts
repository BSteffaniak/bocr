import groovy.json.JsonSlurper
import org.gradle.internal.os.OperatingSystem
import java.io.File
import java.net.URI
import java.security.MessageDigest

plugins {
    base
}

val workspaceRoot = layout.projectDirectory.dir("../..").asFile
val generatedDir = layout.projectDirectory.dir("app/src/main/java").asFile
val generatedJniLibsDir = layout.projectDirectory.dir("generated/jniLibs").asFile
val generatedTessdataDir = layout.projectDirectory.dir("generated/assets/tessdata").asFile

// The Rust core links Tesseract through bcode, whose build script would otherwise embed
// traineddata into the library. The app ships traineddata as assets instead (fetchTessdata).
val cargoEnvironment = mapOf("BCODE_TESSDATA_PREFIX" to "/nonexistent")

data class AndroidAbi(
    val abi: String,
    /** The NDK sysroot's library directory for this ABI (also the Rust target triple). */
    val triple: String,
)

/** On-device neural voices (cargo feature `neural-tts`); `-Pbocr.android.neuralTts=false` disables. */
fun neuralTtsEnabled(): Boolean = (findProperty("bocr.android.neuralTts") as String?) != "false"

/** sherpa-onnx shared libraries the `neural-tts` core loads at runtime. */
val sherpaOnnxVersion = "v1.13.8"
val sherpaOnnxLibs = listOf("libsherpa-onnx-c-api.so", "libonnxruntime.so")

/** Where bocr_tts's build script caches the prebuilt sherpa-onnx for [triple]. */
fun sherpaOnnxDir(triple: String): File {
    val cache = System.getenv("BOCR_SHERPA_ONNX_CACHE")?.takeIf { it.isNotBlank() }?.let(::File)
        ?: File(System.getProperty("user.home"), ".cache/bocr/sherpa-onnx")
    return cache.resolve(sherpaOnnxVersion).resolve(triple)
}

fun androidAbisForBuild(): List<AndroidAbi> {
    val configured = (findProperty("bocr.android.abis") as String?)
        ?.split(',')
        ?.map { it.trim() }
        ?.filter { it.isNotEmpty() }
        ?.toSet()
        ?: setOf("arm64-v8a")

    val all = listOf(
        AndroidAbi(abi = "arm64-v8a", triple = "aarch64-linux-android"),
        AndroidAbi(abi = "x86_64", triple = "x86_64-linux-android"),
        AndroidAbi(abi = "armeabi-v7a", triple = "arm-linux-androideabi"),
    )

    return all.filter { it.abi in configured }
}

/**
 * Extra shared libraries cargo-ndk produces that the app loads too (e.g. a future
 * neural-TTS `libonnxruntime.so`): `-Pbocr.android.extraFfiLibs=libonnxruntime.so,...`.
 */
fun extraFfiLibs(): Set<String> =
    (findProperty("bocr.android.extraFfiLibs") as String?)
        ?.split(',')
        ?.map { it.trim() }
        ?.filter { it.isNotEmpty() }
        ?.toSet()
        ?: emptySet()

fun Project.runChecked(
    command: List<String>,
    workingDir: File,
    environment: Map<String, String> = emptyMap(),
) {
    val process = ProcessBuilder(command)
        .directory(workingDir)
        .redirectErrorStream(true)
        .apply {
            val env = environment()
            for ((key, value) in environment) {
                env[key] = value
            }
        }
        .start()
    val output = process.inputStream.bufferedReader().readText()
    val exitCode = process.waitFor()
    if (exitCode != 0) {
        throw GradleException("Command failed (${command.joinToString(" ")}):\n$output")
    }
}

/** The NDK's prebuilt toolchain directory for this build machine. */
fun ndkHostTag(): String {
    val os = OperatingSystem.current()
    return when {
        os.isMacOsX -> "darwin-x86_64"
        os.isWindows -> "windows-x86_64"
        else -> "linux-x86_64"
    }
}

/** Cargo's target directory (honors CARGO_TARGET_DIR and .cargo/config). */
fun cargoTargetDirectory(): File {
    val metadataProcess = ProcessBuilder(
        "cargo", "metadata", "--offline", "--no-deps", "--format-version", "1",
    )
        .directory(workspaceRoot)
        .redirectError(ProcessBuilder.Redirect.INHERIT)
        .start()
    val metadataOutput = metadataProcess.inputStream.bufferedReader().use { it.readText() }
    if (metadataProcess.waitFor() != 0) {
        throw GradleException("cargo metadata failed while resolving the cargo target directory")
    }
    val metadata = JsonSlurper().parseText(metadataOutput) as? Map<*, *>
        ?: throw GradleException("cargo metadata did not return a JSON object")
    return (metadata["target_directory"] as? String)
        ?.takeIf { it.isNotBlank() }
        ?.let(::File)
        ?.takeIf { it.isAbsolute }
        ?: throw GradleException("cargo metadata did not return an absolute target_directory")
}

val buildAndroidFfiLibs = tasks.register("buildAndroidFfiLibs") {
    group = "bocr"
    description = "Builds bocr_mobile_ffi Android .so files for configured ABIs"

    doLast {
        val abis = androidAbisForBuild()
        if (abis.isEmpty()) {
            throw GradleException("No Android ABIs selected. Set -Pbocr.android.abis=arm64-v8a,x86_64")
        }

        if (
            System.getenv("ANDROID_SDK_ROOT").isNullOrBlank() &&
            System.getenv("ANDROID_HOME").isNullOrBlank()
        ) {
            throw GradleException("ANDROID_SDK_ROOT (or ANDROID_HOME) must be set for cargo-ndk")
        }

        val hasCargoNdk = runCatching {
            runChecked(command = listOf("cargo", "ndk", "--version"), workingDir = workspaceRoot)
        }.isSuccess
        if (!hasCargoNdk) {
            throw GradleException(
                "cargo-ndk is required for Android FFI builds. Enter 'nix develop .#android' (or use scripts/android.sh).",
            )
        }

        // cargo-ndk copies every shared library the build produced (dylib crates
        // included); start clean so only what the app loads is packaged.
        generatedJniLibsDir.deleteRecursively()
        generatedJniLibsDir.mkdirs()
        val ndkRoot = listOfNotNull(System.getenv("ANDROID_NDK_HOME"), System.getenv("ANDROID_NDK_ROOT"))
            .map(::File)
            .firstOrNull { it.exists() }
            ?: throw GradleException("ANDROID_NDK_HOME must name the NDK (enter 'nix develop .#android')")

        // -Pbocr.android.cargoRelease=true builds the core optimized, as a phone
        // install wants it. Release app builds always get the optimized core.
        val cargoRelease = (findProperty("bocr.android.cargoRelease") as String?) == "true" ||
            gradle.startParameter.taskNames.any { it.contains("Release") }
        // The `mobile` profile (workspace Cargo.toml): fat LTO, optimized for size.
        val cargoProfileArgs = if (cargoRelease) listOf("--profile", "mobile") else emptyList()
        val neural = neuralTtsEnabled()
        val featureArgs = if (neural) listOf("--features", "neural-tts") else emptyList()
        val extras = extraFfiLibs()
        for (target in abis) {
            runChecked(
                command = listOf(
                    "cargo", "ndk",
                    "-t", target.abi,
                    "-o", generatedJniLibsDir.absolutePath,
                    "-P", "29",
                    "build", "-p", "bocr_mobile_ffi",
                ) + featureArgs + cargoProfileArgs,
                workingDir = workspaceRoot,
                environment = cargoEnvironment,
            )

            val abiDir = generatedJniLibsDir.resolve(target.abi)
            val outputLib = abiDir.resolve("libbocr_mobile_ffi.so")
            if (!outputLib.exists()) {
                throw GradleException("Expected output library not found at ${outputLib.absolutePath}")
            }
            for (extra in extras) {
                if (!abiDir.resolve(extra).exists()) {
                    throw GradleException("Extra library $extra (bocr.android.extraFfiLibs) was not built for ${target.abi}")
                }
            }
            // Statically linked dependencies built as dylibs too; the app loads only ours.
            abiDir.listFiles()
                ?.filter { it != outputLib && it.name !in extras }
                ?.forEach { it.delete() }
            if (neural) {
                // The neural-tts core dlopens/links sherpa-onnx and onnxruntime; ship them.
                val sherpaDir = sherpaOnnxDir(target.triple)
                for (name in sherpaOnnxLibs) {
                    val lib = sherpaDir.resolve(name)
                    if (!lib.exists()) {
                        throw GradleException(
                            "$name not found in $sherpaDir (bocr_tts's build downloads it; or build with -Pbocr.android.neuralTts=false)",
                        )
                    }
                    lib.copyTo(abiDir.resolve(name), overwrite = true)
                }
            }
            // C++ (Tesseract) links the NDK's shared C++ runtime, which an app ships itself.
            val libcxx = ndkRoot.resolve(
                "toolchains/llvm/prebuilt/${ndkHostTag()}/sysroot/usr/lib/${target.triple}/libc++_shared.so",
            )
            if (!libcxx.exists()) {
                throw GradleException("NDK C++ runtime not found at ${libcxx.absolutePath}")
            }
            libcxx.copyTo(abiDir.resolve("libc++_shared.so"), overwrite = true)
        }
    }
}

val cargoBuildMobileFfi = tasks.register<Exec>("cargoBuildMobileFfi") {
    group = "bocr"
    description = "Builds bocr_mobile_ffi and its uniffi-bindgen for the host (binding generation)"
    workingDir = workspaceRoot
    environment(cargoEnvironment)
    commandLine("cargo", "build", "-p", "bocr_mobile_ffi")
}

val generateUniffiKotlinBindings = tasks.register<Exec>("generateUniffiKotlinBindings") {
    group = "bocr"
    description = "Generates Kotlin bindings from bocr_mobile_ffi via UniFFI"
    dependsOn(cargoBuildMobileFfi)

    doFirst {
        generatedDir.mkdirs()

        val os = OperatingSystem.current()
        val libraryName = when {
            os.isWindows -> "bocr_mobile_ffi.dll"
            os.isMacOsX -> "libbocr_mobile_ffi.dylib"
            else -> "libbocr_mobile_ffi.so"
        }
        val debugDir = cargoTargetDirectory().resolve("debug")
        val libraryPath = debugDir.resolve(libraryName)
        if (!libraryPath.exists()) {
            throw GradleException("Expected library not found at $libraryPath")
        }
        // The crate's own uniffi-bindgen binary, so its UniFFI version is the library's.
        val bindgenPath = debugDir.resolve(if (os.isWindows) "uniffi-bindgen.exe" else "uniffi-bindgen")
        if (!bindgenPath.exists()) {
            throw GradleException("Expected uniffi-bindgen not found at $bindgenPath")
        }

        workingDir = workspaceRoot
        commandLine(
            bindgenPath.absolutePath,
            "generate",
            "--metadata-no-deps",
            "--library", libraryPath.absolutePath,
            "--language", "kotlin",
            "--out-dir", generatedDir.absolutePath,
        )
    }
}

/** A traineddata file the app ships, pinned by commit and content hash. */
data class Tessdata(val fileName: String, val url: String, val sha256: String)

val tessdataFiles = listOf(
    // Both the instant header/footer pass and full pages (eng_fast: 2.2x faster than
    // tessdata_best on real phone photos, same accuracy on the truth pages).
    Tessdata(
        fileName = "eng_fast.traineddata",
        url = "https://github.com/tesseract-ocr/tessdata_fast/raw/87416418657359cb625c412a48b6e1d6d41c29bd/eng.traineddata",
        sha256 = "7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2",
    ),
)

fun sha256Of(file: File): String {
    val digest = MessageDigest.getInstance("SHA-256")
    file.inputStream().use { input ->
        val buffer = ByteArray(1 shl 16)
        while (true) {
            val read = input.read(buffer)
            if (read < 0) break
            digest.update(buffer, 0, read)
        }
    }
    return digest.digest().joinToString("") { "%02x".format(it) }
}

val fetchTessdata = tasks.register("fetchTessdata") {
    group = "bocr"
    description = "Downloads the pinned traineddata the app ships as assets (skipped when cached)"
    outputs.dir(generatedTessdataDir)

    doLast {
        generatedTessdataDir.mkdirs()
        // Files no longer shipped (e.g. eng.traineddata) must not linger in the assets.
        val shipped = tessdataFiles.map { it.fileName }.toSet()
        generatedTessdataDir.listFiles { file -> file.name.endsWith(".traineddata") && file.name !in shipped }
            ?.forEach { stale ->
                logger.lifecycle("Removing ${stale.name} (no longer shipped)")
                stale.delete()
            }
        for (data in tessdataFiles) {
            val target = generatedTessdataDir.resolve(data.fileName)
            if (target.exists() && sha256Of(target) == data.sha256) {
                continue
            }
            logger.lifecycle("Downloading ${data.fileName} from ${data.url}")
            val partial = generatedTessdataDir.resolve("${data.fileName}.part")
            URI(data.url).toURL().openStream().use { input ->
                partial.outputStream().use { output -> input.copyTo(output) }
            }
            val actual = sha256Of(partial)
            if (actual != data.sha256) {
                partial.delete()
                throw GradleException("${data.fileName}: SHA-256 $actual does not match the pinned ${data.sha256}")
            }
            if (!partial.renameTo(target)) {
                partial.copyTo(target, overwrite = true)
                partial.delete()
            }
        }
    }
}

project(":app") {
    tasks.matching { it.name == "preBuild" }.configureEach {
        dependsOn(buildAndroidFfiLibs)
        dependsOn(generateUniffiKotlinBindings)
        dependsOn(fetchTessdata)
    }
}
