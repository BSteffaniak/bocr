plugins {
    id("com.android.application") version "9.1.0"
    id("org.jetbrains.kotlin.plugin.compose") version "2.2.0"
}

android {
    namespace = "io.bocr.android"
    // These three match the SDK `nix develop .#android` provides (flake.nix); that SDK is
    // read-only, so Gradle cannot download a version it lacks. Change both together.
    compileSdk = 36
    buildToolsVersion = "36.0.0"
    ndkVersion = "29.0.14206865"

    defaultConfig {
        applicationId = "io.bocr.android"
        minSdk = 29
        targetSdk = 36
        // Release builds are stamped by `scripts/android.sh release-apk`; the code must grow
        // with every build a phone updates to.
        versionCode = (findProperty("bocr.android.versionCode") as String?)?.toInt() ?: 1
        versionName = (findProperty("bocr.android.versionName") as String?) ?: "0.0.1-dev"
        manifestPlaceholders["appLabel"] = "bocr"
        // Scan-diagnostics pairing (debug builds only, see below); empty turns it off.
        buildConfigField("String", "FEEDBACK_URL", "\"\"")
        buildConfigField("String", "FEEDBACK_TOKEN", "\"\"")
        buildConfigField("String", "FEEDBACK_PIN", "\"\"")
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        // Package only the ABIs the Rust core was built for (buildAndroidFfiLibs): a device
        // that finds JNA's libraries for its ABI but not ours would fail to load the core.
        ndk {
            abiFilters += ((findProperty("bocr.android.abis") as String?) ?: "arm64-v8a")
                .split(',')
                .map { it.trim() }
                .filter { it.isNotEmpty() }
        }
    }

    // Release signing comes from Gradle properties or the environment, never the
    // repository: bocr.android.keystore / BOCR_ANDROID_KEYSTORE (a keystore file),
    // bocr.android.keystorePassword / BOCR_ANDROID_KEYSTORE_PASSWORD,
    // bocr.android.keyAlias / BOCR_ANDROID_KEY_ALIAS and bocr.android.keyPassword /
    // BOCR_ANDROID_KEY_PASSWORD (defaults to the keystore's). `scripts/android.sh
    // keystore` makes a local one. Without them a release build is left unsigned.
    fun signingSetting(property: String, env: String): String? =
        (findProperty(property) as String?)?.takeIf { it.isNotBlank() }
            ?: System.getenv(env)?.takeIf { it.isNotBlank() }
    val releaseKeystore = signingSetting("bocr.android.keystore", "BOCR_ANDROID_KEYSTORE")
    val releaseSigning = releaseKeystore?.let { path ->
        val storePassword = signingSetting("bocr.android.keystorePassword", "BOCR_ANDROID_KEYSTORE_PASSWORD")
            ?: throw GradleException("bocr.android.keystore is set but its password is not")
        signingConfigs.create("release") {
            storeFile = file(path)
            this.storePassword = storePassword
            keyAlias = signingSetting("bocr.android.keyAlias", "BOCR_ANDROID_KEY_ALIAS") ?: "bocr"
            keyPassword = signingSetting("bocr.android.keyPassword", "BOCR_ANDROID_KEY_PASSWORD") ?: storePassword
        }
    }

    buildTypes {
        // Debug builds are signed with each machine's own debug key, so they get their own
        // id and name: they install beside the signed release app instead of clashing.
        debug {
            applicationIdSuffix = ".debug"
            manifestPlaceholders["appLabel"] = "bocr debug"
            // Pairs the app with this machine's diagnostics receiver: `scripts/android.sh
            // share` passes the receiver's address, token and certificate SHA-256.
            fun feedback(name: String) =
                ((findProperty("bocr.feedback.$name") as String?) ?: "").filter { it.isLetterOrDigit() || it in ":/._-" }
            buildConfigField("String", "FEEDBACK_URL", "\"${feedback("url")}\"")
            buildConfigField("String", "FEEDBACK_TOKEN", "\"${feedback("token")}\"")
            buildConfigField("String", "FEEDBACK_PIN", "\"${feedback("pin")}\"")
        }

        release {
            isMinifyEnabled = true
            releaseSigning?.let { signingConfig = it }
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro",
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_21
        targetCompatibility = JavaVersion.VERSION_21
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }

    sourceSets {
        getByName("main").jniLibs.srcDirs(file("../generated/jniLibs"))
        // eng.traineddata / eng_fast.traineddata from `fetchTessdata`.
        getByName("main").assets.srcDirs(file("../generated/assets"))
    }

    androidResources {
        // traineddata is copied out to filesDir on first launch; storing it uncompressed
        // makes that copy a plain read.
        noCompress += "traineddata"
    }

    testOptions {
        unitTests.isReturnDefaultValues = true
    }
}

dependencies {
    implementation(platform("androidx.compose:compose-bom:2026.03.01"))

    implementation("androidx.activity:activity-compose:1.11.0")
    implementation("androidx.core:core-ktx:1.17.0")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.9.4")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.9.4")
    implementation("androidx.lifecycle:lifecycle-viewmodel-ktx:2.9.4")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.9.4")
    implementation("androidx.navigation:navigation-compose:2.9.5")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.10.2")

    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-extended:1.7.8")
    debugImplementation("androidx.compose.ui:ui-tooling")

    val camerax = "1.5.1"
    implementation("androidx.camera:camera-core:$camerax")
    implementation("androidx.camera:camera-camera2:$camerax")
    implementation("androidx.camera:camera-lifecycle:$camerax")
    implementation("androidx.camera:camera-view:$camerax")

    val media3 = "1.8.0"
    implementation("androidx.media3:media3-session:$media3")
    implementation("androidx.media3:media3-common:$media3")

    implementation("net.java.dev.jna:jna:5.17.0@aar")

    testImplementation("junit:junit:4.13.2")
    testImplementation("org.jetbrains.kotlinx:kotlinx-coroutines-test:1.10.2")

    androidTestImplementation("androidx.test:core-ktx:1.7.0")
    androidTestImplementation("androidx.test.ext:junit:1.3.0")
    androidTestImplementation("androidx.test:runner:1.7.0")
    androidTestImplementation("androidx.test:rules:1.7.0")
}
