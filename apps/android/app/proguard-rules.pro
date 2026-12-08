# UniFFI bindings call into Rust through JNA, which finds classes and methods by
# reflection: keep both intact.
-keep class com.sun.jna.** { *; }
-keepclassmembers class * extends com.sun.jna.** { public *; }
-keep class uniffi.** { *; }
-dontwarn java.awt.**
