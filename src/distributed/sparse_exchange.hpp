#pragma once

#include <mpi.h>

#include <algorithm>
#include <climits>
#include <stdexcept>
#include <vector>

// Messages between ranks that do not know who will write to them (requests for ghosts, migrating particles).
// Used by: voronoi::DistributedMesh.
namespace voronoi::distributed {

// Bytes to or from one rank.
struct Message {
    int rank = 0;
    std::vector<char> bytes;
};

// Sends every message of `out` and returns the messages other ranks sent to this one, by rank. Collective: every rank
// of `comm` calls it, with any number of messages (none too). No rank learns or stores anything about ranks it does
// not exchange with, and no step costs more than the messages themselves and a barrier: the "NBX" algorithm of
// Hoefler, Siebert & Lumsdaine (2010), synchronous sends answered by probes, then a non-blocking barrier once this
// rank's sends have been received.
// Used by: DistributedMesh (ghost requests, migration).
inline std::vector<Message> sparse_exchange(MPI_Comm comm, const std::vector<Message>& out, int tag) {
    std::vector<MPI_Request> sends(out.size(), MPI_REQUEST_NULL);
    for (std::size_t i = 0; i < out.size(); ++i) {
        if (out[i].bytes.size() > static_cast<std::size_t>(INT_MAX))
            throw std::length_error("voronoi::distributed::sparse_exchange: a message of more than 2^31 bytes");
        MPI_Issend(out[i].bytes.data(), static_cast<int>(out[i].bytes.size()), MPI_BYTE, out[i].rank, tag, comm,
                   &sends[i]);
    }
    std::vector<Message> in;
    MPI_Request barrier = MPI_REQUEST_NULL;
    bool delivered = false;
    for (;;) {
        int found = 0;
        MPI_Status status;
        MPI_Iprobe(MPI_ANY_SOURCE, tag, comm, &found, &status);
        if (found) {
            int count = 0;
            MPI_Get_count(&status, MPI_BYTE, &count);
            Message message{status.MPI_SOURCE, std::vector<char>(static_cast<std::size_t>(count))};
            MPI_Recv(message.bytes.data(), count, MPI_BYTE, status.MPI_SOURCE, tag, comm, MPI_STATUS_IGNORE);
            in.push_back(std::move(message));
            continue;
        }
        int done = 0;
        if (!delivered) {
            MPI_Testall(static_cast<int>(sends.size()), sends.data(), &done, MPI_STATUSES_IGNORE);
            if (done) {
                MPI_Ibarrier(comm, &barrier);
                delivered = true;
            }
        } else {
            MPI_Test(&barrier, &done, MPI_STATUS_IGNORE);
            if (done) break;
        }
    }
    std::sort(in.begin(), in.end(), [](const Message& a, const Message& b) { return a.rank < b.rank; });
    return in;
}

}  // namespace voronoi::distributed
