package io.bocr.android

import io.bocr.android.data.BocrError
import io.bocr.android.data.BocrRepository
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import uniffi.bocr_mobile_ffi.BocrApiInterface
import uniffi.bocr_mobile_ffi.BocrFfiException
import uniffi.bocr_mobile_ffi.BookFfi
import java.lang.reflect.InvocationHandler
import java.lang.reflect.Proxy

class BocrRepositoryTest {
    /** A fake core: [handler] answers by method name; anything else is "not implemented". */
    private fun fakeApi(handler: (String, Array<out Any?>) -> Any?): BocrApiInterface =
        Proxy.newProxyInstance(
            BocrApiInterface::class.java.classLoader,
            arrayOf(BocrApiInterface::class.java),
            InvocationHandler { _, method, args -> handler(method.name, args ?: emptyArray()) },
        ) as BocrApiInterface

    private val book = BookFfi(7, "Walden", "Thoreau", 1, 2)

    @Test
    fun mapsFfiErrorsToBocrErrors() = runTest {
        val repository = BocrRepository(
            { fakeApi { name, _ -> if (name == "createBook") throw BocrFfiException.NotFound("book 3") else null } },
            StandardTestDispatcher(testScheduler),
        )
        val error = repository.createBook("x", null).exceptionOrNull() as BocrError
        assertEquals(BocrError.Kind.NotFound, error.kind)
        assertEquals("book 3", error.detail)
        assertEquals("Not found: book 3", error.userMessage)
    }

    @Test
    fun aCoreThatFailsToOpenFailsEveryCall() = runTest {
        var opens = 0
        val repository = BocrRepository(
            {
                opens++
                throw UnsatisfiedLinkError("libbocr_mobile_ffi.so not found")
            },
            StandardTestDispatcher(testScheduler),
        )
        val first = repository.listBooks().exceptionOrNull() as BocrError
        val second = repository.bookText(1).exceptionOrNull() as BocrError
        assertEquals(BocrError.Kind.Unavailable, first.kind)
        assertEquals(BocrError.Kind.Unavailable, second.kind)
        assertEquals("the core is opened once", 1, opens)
        assertEquals(false, repository.neuralTtsAvailable())
    }

    @Test
    fun unexpectedExceptionsBecomeInternalErrors() = runTest {
        val repository = BocrRepository(
            { fakeApi { _, _ -> throw IllegalStateException("destroyed") } },
            StandardTestDispatcher(testScheduler),
        )
        val error = repository.voices().exceptionOrNull() as BocrError
        assertEquals(BocrError.Kind.Internal, error.kind)
        assertEquals("Destroyed", error.userMessage)
    }

    @Test
    fun successfulChangesBumpTheRevisionAndFailuresDoNot() = runTest {
        val repository = BocrRepository(
            {
                fakeApi { name, args ->
                    when (name) {
                        "createBook" -> book.copy(title = args[0] as String, author = args[1] as String?)
                        "deleteBook" -> throw BocrFfiException.Storage("disk full")
                        else -> null
                    }
                }
            },
            StandardTestDispatcher(testScheduler),
        )
        val created = repository.createBook("  Walden  ", "  ").getOrThrow()
        assertEquals("Walden", created.title)
        assertEquals("blank author becomes null", null, created.author)
        assertEquals(1L, repository.revision.value)
        assertTrue(repository.deleteBook(7).isFailure)
        assertEquals(1L, repository.revision.value)
    }
}
