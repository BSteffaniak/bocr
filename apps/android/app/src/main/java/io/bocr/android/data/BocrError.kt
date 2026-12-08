package io.bocr.android.data

import uniffi.bocr_mobile_ffi.BocrFfiException

/** A failed core call, with a message fit to show the user. */
class BocrError(
    val kind: Kind,
    val detail: String,
    cause: Throwable? = null,
) : Exception(detail, cause) {
    enum class Kind { Storage, NotFound, Recognition, InvalidArgument, Speech, Export, Internal, Unavailable }

    /** One line for a snackbar or an inline error. */
    val userMessage: String
        get() = when (kind) {
            Kind.Storage -> "Storage problem: $detail"
            Kind.NotFound -> "Not found: $detail"
            Kind.Recognition -> "Recognition failed: $detail"
            Kind.InvalidArgument -> detail.replaceFirstChar { it.uppercase() }
            Kind.Speech -> "Speech problem: $detail"
            Kind.Export -> "Export failed: $detail"
            Kind.Internal -> detail.replaceFirstChar { it.uppercase() }
            Kind.Unavailable -> "The bocr engine is unavailable: $detail"
        }

    companion object {
        /** Maps anything a core call can throw to a [BocrError]. */
        fun from(error: Throwable): BocrError = when (error) {
            is BocrError -> error
            // Checked exceptions thrown through a dynamic proxy (test fakes) arrive wrapped.
            is java.lang.reflect.UndeclaredThrowableException ->
                from(error.undeclaredThrowable ?: error.cause ?: error)
            is BocrFfiException -> {
                val detail = ffiDetail(error)
                val kind = when (error) {
                    is BocrFfiException.Storage -> Kind.Storage
                    is BocrFfiException.NotFound -> Kind.NotFound
                    is BocrFfiException.Recognition -> Kind.Recognition
                    is BocrFfiException.InvalidArgument -> Kind.InvalidArgument
                    is BocrFfiException.Speech -> Kind.Speech
                    is BocrFfiException.Export -> Kind.Export
                    is BocrFfiException.Internal -> Kind.Internal
                }
                BocrError(kind, detail, error)
            }
            // The native library failed to load (missing ABI, missing libc++_shared).
            is UnsatisfiedLinkError, is NoClassDefFoundError, is ExceptionInInitializerError ->
                BocrError(Kind.Unavailable, error.message ?: error.javaClass.simpleName, error)
            else -> BocrError(Kind.Internal, error.message ?: error.javaClass.simpleName, error)
        }

        /** The core's description of the failure (each variant carries `detail`). */
        fun ffiDetail(error: BocrFfiException): String =
            when (error) {
                is BocrFfiException.Storage -> error.detail
                is BocrFfiException.NotFound -> error.detail
                is BocrFfiException.Recognition -> error.detail
                is BocrFfiException.InvalidArgument -> error.detail
                is BocrFfiException.Speech -> error.detail
                is BocrFfiException.Export -> error.detail
                is BocrFfiException.Internal -> error.detail
            }.ifBlank { "unknown error" }
    }
}

/** The user-facing text of any failure. */
val Throwable.userMessage: String
    get() = BocrError.from(this).userMessage
