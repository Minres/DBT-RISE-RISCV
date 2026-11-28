/*******************************************************************************
 * Copyright (C) 2025 MINRES Technologies GmbH
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *    this list of conditions and the following disclaimer in the documentation
 *    and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its contributors
 *    may be used to endorse or promote products derived from this software
 *    without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 *
 * Contributors:
 *       eyck@minres.com - initial implementation
 ******************************************************************************/

#include "memory_if.h"
#include <algorithm>
#include <stdexcept>

namespace iss {
namespace mem {
checkpoint_if::checkpoint_hndl memory_hierarchy::create() {
    auto res = snapshots.try_emplace(++handle); // res is a pair of iterator and bool
    if(!res.second)
        return 0;
    auto it = res.first;
    auto& checkpoints = it->second; // std::vector<element_checkpoint>
    try {
        checkpoints.reserve(hierarchy.size());
        auto root_elem = root_set ? hierarchy[0] : nullptr;
        for(size_t i = root_set ? 1 : 0; i < hierarchy.size(); ++i) {
            if(hierarchy[i] != root_elem) {
                auto* elem_checkpoint = hierarchy[i]->get_checkpoint_if();
                if(elem_checkpoint && std::none_of(checkpoints.begin(), checkpoints.end(),
                                                   [elem_checkpoint](const element_checkpoint& e) { return e.first == elem_checkpoint; }))
                    checkpoints.emplace_back(elem_checkpoint, elem_checkpoint->create());
            }
        }
    } catch(...) {
        for(auto& checkpoint : checkpoints)
            checkpoint.first->drop(checkpoint.second);
        snapshots.erase(handle);
        throw;
    }
    return handle;
}

bool memory_hierarchy::restore(checkpoint_hndl handle) {
    auto it = snapshots.find(handle);
    if(it == snapshots.end())
        return false;
    auto success = true;
    for(auto& checkpoint : it->second)
        success &= checkpoint.first->restore(checkpoint.second);
    return success;
}

bool memory_hierarchy::drop(checkpoint_hndl handle) {
    auto it = snapshots.find(handle);
    if(it == snapshots.end())
        return false;
    bool success = true;
    for(auto& element : it->second)
        success &= element.first->drop(element.second);
    snapshots.erase(it);
    return success;
}

void memory_hierarchy::root(memory_elem& e) {
    check_mutable();
    hierarchy.push_front(&e);
    root_set = true;
    update_chain();
}
void memory_hierarchy::prepend(memory_elem& e) {
    check_mutable();
    if(root_set)
        hierarchy.insert(hierarchy.begin() + 1, &e);
    else
        hierarchy.push_front(&e);
    update_chain();
}
void memory_hierarchy::append(memory_elem& e) {
    check_mutable();
    hierarchy.push_back(&e);
    update_chain();
}
void memory_hierarchy::insert_before_last(memory_elem& e) {
    check_mutable();
    hierarchy.insert(hierarchy.begin() + hierarchy.size() - 1, &e);
    update_chain();
}
void memory_hierarchy::insert_after_first(memory_elem& e) {
    check_mutable();
    hierarchy.insert(hierarchy.begin() + 1, &e);
    update_chain();
}
void memory_hierarchy::replace_last(memory_elem& e) {
    check_mutable();
    auto old = hierarchy.back();
    auto it = std::find_if(std::begin(owned_elems), std::end(owned_elems),
                           [old](std::unique_ptr<memory_elem> const& p) { return p.get() == old; });
    hierarchy.pop_back();
    if(it != std::end(owned_elems))
        owned_elems.erase(it);
    hierarchy.push_back(&e);
    update_chain();
}
void memory_hierarchy::check_mutable() const {
    if(!snapshots.empty())
        throw std::logic_error("Drop memory checkpoints before changing the hierarchy");
}

void memory_hierarchy::update_chain() {
    bool tail = false;
    for(size_t i = 1; i < hierarchy.size(); ++i) {
        hierarchy[i - 1]->set_next(hierarchy[i]->get_mem_if());
    }
}

void memory_hierarchy::prepend(std::unique_ptr<memory_elem>&& p) {
    prepend(*p);
    owned_elems.push_back(std::move(p));
}

void memory_hierarchy::append(std::unique_ptr<memory_elem>&& p) {
    append(*p);
    owned_elems.push_back(std::move(p));
}

void memory_hierarchy::insert_before_last(std::unique_ptr<memory_elem>&& p) {
    insert_before_last(*p);
    owned_elems.push_back(std::move(p));
}

void memory_hierarchy::insert_after_first(std::unique_ptr<memory_elem>&& p) {
    insert_after_first(*p);
    owned_elems.push_back(std::move(p));
}

void memory_hierarchy::replace_last(std::unique_ptr<memory_elem>&& p) {
    replace_last(*p);
    owned_elems.push_back(std::move(p));
}

} // namespace mem
} // namespace iss
