namespace Llama3.Mind

open System.IO
open Llama3.Core

/// Where the files of minds live (block 13, section 1): under a root, a mind is the directory
/// <c>&lt;root&gt;/&lt;user&gt;/&lt;chat&gt;/</c> (each name one MindNames segment) and the root
/// also holds the cache of model fingerprints (<c>%models/</c>, the '%' keeping it apart from
/// every user directory). Inside a mind: the format marker, the journal, the episode table's
/// snapshot, the views (one directory per kind and model-dependent key), the KV sessions (one file
/// per model) and the events; the claim's lock file is DirectoryClaim's and the journal's own files
/// the Journal's. Every other path a mind's code opens comes from here.
module MindLayout =

    /// The cache of model fingerprints under the root.
    [<Literal>]
    let ModelsDirectory = "%models"

    /// The format marker (MindFormat).
    [<Literal>]
    let FormatFile = "format"

    /// The mind's journal (block 12).
    [<Literal>]
    let JournalDirectory = "journal"

    /// The episode table's snapshot and its temporary files.
    [<Literal>]
    let SnapshotDirectory = "snap"

    /// The snapshot inside SnapshotDirectory.
    [<Literal>]
    let SnapshotFile = "episodes.snap"

    /// The views derived from the journal.
    [<Literal>]
    let ViewsDirectory = "views"

    /// The conversation's KV sessions, one per model.
    [<Literal>]
    let SessionsDirectory = "kv"

    /// The mind's events (EventLog).
    [<Literal>]
    let EventsFile = "events.bin"

    /// The directory of the mind of the user and chat segments <paramref name="user"/> and
    /// <paramref name="chat"/> (MindNames.segment) under <paramref name="root"/>, absolute.
    let mind (root: string) (user: string) (chat: string) = Path.Combine(Path.GetFullPath root, user, chat)

    /// The format marker of the mind in <paramref name="mindPath"/>.
    let format (mindPath: string) = Path.Combine(mindPath, FormatFile)

    /// The journal directory of the mind in <paramref name="mindPath"/>.
    let journal (mindPath: string) = Path.Combine(mindPath, JournalDirectory)

    /// The snapshot directory of the mind in <paramref name="mindPath"/>.
    let snapshotDirectory (mindPath: string) = Path.Combine(mindPath, SnapshotDirectory)

    /// The episode table's snapshot of the mind in <paramref name="mindPath"/>.
    let snapshot (mindPath: string) = Path.Combine(mindPath, SnapshotDirectory, SnapshotFile)

    /// The kind of the token views' directories (TokenView).
    [<Literal>]
    let TokensView = "tokens"

    /// The kind of the embedding views' directories (EmbeddingView).
    [<Literal>]
    let EmbeddingsView = "embeddings"

    let private view (mindPath: string) (kind: string) (key: Fingerprint) = Path.Combine(mindPath, ViewsDirectory, $"%s{kind}-%O{key}")

    /// The directory of the token view of <paramref name="key"/> of the mind in
    /// <paramref name="mindPath"/>.
    let tokenView (mindPath: string) (key: Fingerprint) = view mindPath TokensView key

    /// The directory of the embedding view of <paramref name="key"/> of the mind in
    /// <paramref name="mindPath"/>.
    let embeddingView (mindPath: string) (key: Fingerprint) = view mindPath EmbeddingsView key

    /// The KV session file of the model of content fingerprint <paramref name="model"/> for the mind
    /// in <paramref name="mindPath"/>.
    let session (mindPath: string) (model: Fingerprint) = Path.Combine(mindPath, SessionsDirectory, model.ToString() + ".kvs")

    /// The events file of the mind in <paramref name="mindPath"/>.
    let events (mindPath: string) = Path.Combine(mindPath, EventsFile)

    /// The cache directory of model fingerprints under <paramref name="root"/>, absolute.
    let models (root: string) = Path.Combine(Path.GetFullPath root, ModelsDirectory)

    /// The cache file of model fingerprints named <paramref name="name"/> (a hash of the model's
    /// file list, ModelFingerprints) under <paramref name="root"/>.
    let modelFingerprint (root: string) (name: string) = Path.Combine(models root, name + ".fp")
